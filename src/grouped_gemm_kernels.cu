#include "grouped_gemm.h"
#include <cstddef>

namespace {



inline int ceil_divide(int value, int tileSize) { return (value + tileSize - 1) / tileSize; }

// V1 - ek thread ek output calculate karta hai.


__global__ void v1_coalesced_gemm_kernel(const float* X, const float* W, float* Z,int rowStart,int M,int K,int N, int g) {
    int idx = blockIdx.x *blockDim.x+ threadIdx.x;
    if(idx>=M *N) return;
    // Flat index se row/column packed row me group offset add karo.

    int globalRow = rowStart +idx/ N,col = idx %N;
    float sum = 0.0f;

    for(int kIdx = 0; kIdx < K; ++kIdx)
        sum += X[globalRow * K +kIdx] *W[((size_t)g *K + kIdx) *N +col];
    
    Z[globalRow*N+ col] =sum;
}


// V1-V3: GEMM ke baad alag kernel me bias + ReLU, Z se Y.

__global__ void bias_relu_kernel(const float* Z, const float* bias,float* Y,int rowStart,int M,int N, int g) {
    int idx=blockIdx.x *blockDim.x +threadIdx.x;
    
    if(idx>= M* N) return;
    
    int outIdx =rowStart* N+ idx;
    
    Y[outIdx] =fmaxf(0.0f,Z[outIdx]+ bias[g* N+ idx%N]);
}

// V2: 16x16 shared tiles global se load karke threads ke beech reuse.

__global__ void v2_shared_gemm_kernel(const float* X,const float* W,float* Z,int rowStart,int M, int K, int N, int g) {
    __shared__ float tileX[16][16],tileW[16][16];
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = blockIdx.y *16+ ty,col =blockIdx.x* 16+ tx;

    float sum = 0.0f;

    for(int k0 = 0;k0<K;k0 +=16) {

        int xk = k0 +tx, wk =k0 + ty;
        
        tileX[ty][tx] = row<M&& xk< K? X[(rowStart + row) * K + xk] : 0.0f;
        tileW[ty][tx] = wk < K && col< N? W[((size_t)g *K + wk)* N +col] : 0.0f;
        
        __syncthreads();

        #pragma unroll
        for(int kk=0;kk <16; ++kk)
            sum +=tileX[ty][kk]*tileW[kk][tx];

        // Agla K tile load karne se pehle current tile ka use complete ho.
        __syncthreads();
    }

    if(row<M&& col<N)
        Z[(rowStart + row)*N + col]= sum;
}

// V3/V4 mein ek thread ko same column ki 2 ya 4 rows W value reuse hoti hai.
// V3 me fusion false -> Z; V4 me true -> bias + ReLU ke saath Y.

template<int RPT, bool FUSE>
__global__ void v3_v4_register_tiled_kernel(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ b,float* __restrict__ out,int rowStart, int M, int K, int N, int g) 

{

    __shared__ float tileX[8 * RPT][16], tileW[16][16];

    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x* 16 +tx, row0 = blockIdx.y*(8* RPT);

    const size_t wStart = (size_t)g *K*N;

    float acc[RPT];

    #pragma unroll

    for(int i =0; i< RPT; ++i) {
        acc[i] = 0.0f;
    }

    for(int k0 = 0; k0 < K; k0 += 16) {

        #pragma unroll
        for(int i = 0; i < RPT; ++i) {
            // Same thread ki consecutive row slots me 8 rows ka gap hai.
            int sr = ty + 8 * i,localRow = row0 + sr,xk = k0 + tx;

            tileX[sr][tx] = localRow < M && xk < K? X[(rowStart + localRow) * K + xk] : 0.0f;
        }

        // Block me 8 thread rows hain, W ki 16 rows ke liye do loads.
        int k1 = k0 + ty, k2 = k1 + 8;

        tileW[ty][tx] = k1 < K && col < N? W[wStart + k1 * N + col] : 0.0f;
        tileW[ty + 8][tx] = k2 < K && col < N? W[wStart + k2 * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll

        for(int kk = 0; kk < 16; ++kk) {
            // Ek W load se saare row acc update.
            float wv = tileW[kk][tx];
            #pragma unroll
            for(int i = 0; i < RPT; ++i)
                acc[i] += tileX[ty + 8 * i][kk] * wv;
        }

        __syncthreads();
    }

    // Valid outputs hi store karo; fusion flag output stage decide karta hai.

    if(col < N) {

        float bv = FUSE ? b[g * N + col] : 0.0f;
        #pragma unroll
        for(int i=0; i <RPT; ++i) 
        {

            int localRow = row0 +ty+ 8 * i;
            if(localRow < M) {
                float val = acc[i];
                if(FUSE) val= fmaxf(0.0f, val +bv);
                
                out[(rowStart + localRow)*N+ col] =val;
            }
        }
    }
}

// V5: 16x16 ya 32x16 output tile, saare groups ek launch me.


template<int RPT>
__global__ void v5_grouped_register_tiled_kernel(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ b,float* __restrict__ Y,const int* __restrict__ offsets,int K, int N) {

    int g= blockIdx.z,rowStart= offsets[g];

    int M= offsets[g+1]-rowStart,row0 = blockIdx.y* (8*RPT);

    // Poore CTA ka row tile invalid hai, barrier se pehle safely return.
    if(row0>=M)return;

    __shared__ float tileX[8 * RPT][16], tileW[16][16];
    int tx=threadIdx.x,ty= threadIdx.y,col=blockIdx.x*16+tx;
    const size_t wStart =(size_t)g *K* N;
    float acc[RPT];
    #pragma unroll
    for(int i =0; i<RPT; ++i) acc[i] = 0.0f;

    for(int k0= 0; k0< K;k0 += 16) {
        #pragma unroll
        for(int i =0; i< RPT;++i) {

            int sr = ty + 8 * i,localRow = row0 + sr,xk = k0 + tx;

            tileX[sr][tx] = localRow< M && xk < K?X[(rowStart +localRow)* K+xk] : 0.0f;
        }

        int k1= k0+ ty,k2= k1 +8;
        
        tileW[ty][tx] = k1 <K && col < N? W[wStart + k1 * N + col] : 0.0f;
        
        tileW[ty + 8][tx] = k2 <K && col <N? W[wStart + k2 * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for(int kk =0; kk< 16; ++kk) 
        {
            float wv = tileW[kk][tx];
            #pragma unroll
            for(int i =0; i <RPT; ++i)
                acc[i] += tileX[ty+ 8* i][kk] * wv;
        }
        __syncthreads();
    }

    if(col< N) {
        
        float bv = b[g * N + col];
        #pragma unroll
        for(int i = 0; i < RPT; ++i) {
            
            int localRow = row0 + ty + 8 * i;
            
            if(localRow < M)
                Y[(rowStart + localRow) * N + col] =fmaxf(0.0f, acc[i] + bv);
        }
    }
}

// V5: bada 64x64 output tile; 256 threads, 4x4 outputs per thread.

__global__ __launch_bounds__(256)
void v5_grouped_64x64_kernel(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ b,float* __restrict__ Y,const int* __restrict__ offsets, int K, int N) {
    
    int g= blockIdx.z,rowStart =offsets[g],M =offsets[g+ 1]-rowStart;
    
    int row0 = blockIdx.y *64,col0 =blockIdx.x* 64;
    //edge case skip
    if(row0 >= M) return;

    __shared__ float tileX[64][16], tileW[16][64];

    int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    
    const float* Xg =X +(size_t)rowStart* K;
    const float* Wg= W+ (size_t)g *K *N;
    
    const float* bg = b + (size_t)g * N;
    
    float* Yg = Y + (size_t)rowStart * N;
    
    float acc[4][4];
    #pragma unroll
    for(int i = 0; i < 4; ++i) {

        #pragma unroll
        for(int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    for(int k0 = 0; k0 < K; k0 += 16) {

        #pragma unroll
        
        for(int s = 0; s < 4; ++s) {
            int t = tid + s * 256, tr = t / 16, tc = t % 16;
            int lr = row0 + tr, lc = k0 + tc;
            tileX[tr][tc] = lr < M && lc < K
                ? Xg[lr * K + lc] : 0.0f;
        }
        #pragma unroll
        
        for(int s = 0; s < 4; ++s) {
            int t = tid + s * 256, tr = t / 64, tc = t % 64;
            int lr = k0 + tr, lc = col0 + tc;
            tileW[tr][tc] = lr < K && lc < N
                ? Wg[lr * N + lc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for(int kk = 0; kk < 16; ++kk) {
            
            float xreg[4], wreg[4];
            #pragma unroll
            for(int i = 0; i < 4; ++i) xreg[i] = tileX[ty + i * 16][kk];
            #pragma unroll
            for(int j = 0; j < 4; ++j) wreg[j] = tileW[kk][tx + j * 16];
            #pragma unroll
            for(int i = 0; i < 4; ++i) {
                #pragma unroll
                for(int j = 0; j < 4; ++j)
                    acc[i][j] += xreg[i] * wreg[j];
            }
        }
        __syncthreads();
    }
    
    float cb[4];
    #pragma unroll
    for(int j = 0; j < 4; ++j) {
        int col = col0 + tx + j * 16;
        cb[j] = col < N ? bg[col] : 0.0f;
    }
    #pragma unroll
    for(int i = 0; i < 4; ++i) {
        int outRow = row0 + ty + i * 16;
        if(outRow < M) {
            #pragma unroll
            for(int j = 0; j < 4; ++j) {
                int col = col0 + tx + j * 16;
                if(col < N)
                    Yg[outRow * N + col] =
                        fmaxf(0.0f, acc[i][j] + cb[j]);
            }
        }
    }
}

// Bonus mein V5 ka GEMM same, sirf useful CTAs launch karne ki scheduling.
// Prefix array use kiya hai GENERAL DSA concept


struct BonusTileSchedule {
    int prefix[257];  
    int G;
    int nTiles;
};

// binary search use kiya hai simple DSA ka concept


__device__ __forceinline__ void find_bonus_tile(const BonusTileSchedule& schedule, int& g,int& rowTile, int& columnTile) {
    
    int blockId = (int)blockIdx.x;
    
    
    
    int low = 0, high = schedule.G;
    
    while (low+ 1<high) {
        int mid= (low+ high) / 2;
        
        if(schedule.prefix[mid] <= blockId) low = mid;
        
        else high= mid;
    }

    g = low;
    
    
    int localBlock = blockId - schedule.prefix[g];
    
    rowTile = localBlock / schedule.nTiles;
    
    columnTile = localBlock % schedule.nTiles;
}


template<int RPT>
__global__ void bonus_compact_register_tiled_kernel(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ b,float* __restrict__ Y,const int* __restrict__ offsets,int K, int N, BonusTileSchedule schedule) {
    
    __shared__ int sg, srow, scol;
    if(threadIdx.x == 0 && threadIdx.y == 0)
        find_bonus_tile(schedule, sg, srow, scol);
    
        __syncthreads();
    
     int g =sg;

    int rowStart= offsets[g];

    int M = offsets[g+ 1] -rowStart;

    int row0 =srow *(8 *RPT);

    if(row0>= M) return;

    __shared__ float tileX[8 * RPT][16], tileW[16][16];

    int tx = threadIdx.x, ty = threadIdx.y, col = scol * 16 + tx;
    const size_t wStart = (size_t)g * K * N;

    float acc[RPT];

    #pragma unroll
    for(int i = 0; i < RPT; ++i) acc[i] = 0.0f;

    for(int k0 = 0; k0 < K; k0 += 16) {

        #pragma unroll
        for(int i =0; i <RPT;++i) {
            int sr=ty + 8* i,
                localRow =row0 + sr,
                xk= k0+ tx;
            tileX[sr][tx]= localRow < M && xk < K? X[(rowStart+localRow)* K+ xk] : 0.0f;
        }

        int k1 = k0 + ty, k2 = k1 + 8;
        tileW[ty][tx] = k1 < K && col < N ? W[wStart+ k1* N +col] : 0.0f;
        tileW[ty + 8][tx] = k2 < K && col< N ? W[wStart + k2 * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for(int kk = 0; kk < 16; ++kk) {
            float wv = tileW[kk][tx];

            #pragma unroll
            for(int i = 0; i < RPT; ++i)
                acc[i] += tileX[ty + 8 * i][kk] * wv;
        }
        __syncthreads();
    }
    if(col < N) {

        float bv = b[g * N + col];
        #pragma unroll

        for(int i = 0; i < RPT; ++i) {

            int localRow = row0 + ty + 8 * i;

            if(localRow < M)
                Y[(rowStart + localRow) * N + col] =fmaxf(0.0f, acc[i] + bv);
        }
    }
}


__global__ __launch_bounds__(256)
void bonus_compact_64x64_kernel(const float* __restrict__ X,const float* __restrict__ W,const float* __restrict__ b,float* __restrict__ Y,const int* __restrict__ offsets, int K, int N, BonusTileSchedule schedule) {
    
    
    
    __shared__ int sg,srow,scol;
    
    if(threadIdx.x ==0)
        find_bonus_tile(schedule,sg,srow, scol);

    __syncthreads();
    
    int g =sg;
    int rowStart= offsets[g];
    int M= offsets[g+1]- rowStart;
    
    int row0 =srow *64,col0=scol *64;
    
    if(row0 >=M) return;

    __shared__ float tileX[64][16],tileW[16][64];
   
    int tid =threadIdx.x,tx =tid%16,ty= tid/16;
    const float* Xg =X +(size_t)rowStart* K;
    const float* Wg= W+ (size_t)g* K* N;
    const float* bg = b+ (size_t)g* N;
   
    float* Yg = Y + (size_t)rowStart * N;
   
    float acc[4][4];
   
    #pragma unroll
    
    for(int i =0;i <4; ++i) {
        #pragma unroll
        for(int j=0;j< 4;++j) acc[i][j] = 0.0f;
    }

    for(int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for(int s = 0; s < 4; ++s) {
            int t = tid + s * 256, tr = t / 16, tc = t % 16;
            int lr = row0 + tr, lc = k0 + tc;
            tileX[tr][tc] = lr < M && lc < K
                ? Xg[lr * K + lc] : 0.0f;
        }
        #pragma unroll
        for(int s = 0; s < 4; ++s) {
            int t = tid + s * 256, tr = t / 64, tc = t % 64;
            int lr = k0 + tr, lc = col0 + tc;
            tileW[tr][tc] = lr < K && lc < N
                ? Wg[lr * N + lc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for(int kk = 0; kk < 16; ++kk) {
            float xreg[4], wreg[4];
            #pragma unroll
            for(int i = 0; i < 4; ++i) xreg[i] = tileX[ty + i * 16][kk];
            #pragma unroll
            for(int j = 0; j < 4; ++j) wreg[j] = tileW[kk][tx + j * 16];
            #pragma unroll
            for(int i = 0; i < 4; ++i) {
                #pragma unroll
                for(int j = 0; j < 4; ++j)
                    acc[i][j] += xreg[i] * wreg[j];
            }
        }
        __syncthreads();
    }
    float cb[4];
    #pragma unroll
    for(int j = 0; j < 4; ++j) {
        int col = col0 + tx + j * 16;
        cb[j] = col < N ? bg[col] : 0.0f;
    }
    #pragma unroll
    for(int i = 0; i < 4; ++i) {
        int outRow = row0 + ty + i * 16;
        if(outRow < M) {
            #pragma unroll
            for(int j = 0; j < 4; ++j) {
                int col = col0 + tx + j * 16;
                if(col < N)
                    Yg[outRow * N + col] =
                        fmaxf(0.0f, acc[i][j] + cb[j]);
            }
        }
    }
}


inline bool should_use_four_rows(const GroupedGemmProblem& problem, int M) 
{
    return problem.k>= 384 && problem.n>= 256 && M>= 96 && M<= 256;
}


inline cudaError_t check_kernel_launch() { return cudaGetLastError(); }

} 



// V1 launcher 2 launches.

cudaError_t launch_v1(const GroupedGemmProblem& problem, cudaStream_t stream) {
    for(int g =0;g<problem.groups; ++g) {
        int rowStart= problem.h_row_offsets[g],
            M =problem.h_row_offsets[g+1] -rowStart;

        // Empty group ka koi output nahi isliye launch skip.
        
        if(!M) continue;
        
        int numBlocks = ceil_divide(M * problem.n, 256);
        
        v1_coalesced_gemm_kernel<<<numBlocks, 256, 0, stream>>>(problem.x, problem.w, problem.z, rowStart, M, problem.k, problem.n, g);
        
        cudaError_t error = check_kernel_launch();
        
        if(error != cudaSuccess) return error;
        bias_relu_kernel<<<numBlocks, 256, 0, stream>>>(problem.z, problem.bias, problem.y, rowStart, M, problem.n, g);
        
        error = check_kernel_launch();
        
        if(error != cudaSuccess) return error;
    }
    return cudaSuccess;
}

// V2 - 16x16 GEMM block aur alag bias/ReLU launch.
cudaError_t launch_v2(const GroupedGemmProblem& problem, cudaStream_t stream) {
    for(int g =0; g< problem.groups;++g) {
        int rowStart =problem.h_row_offsets[g],M = problem.h_row_offsets[g + 1] - rowStart;
        
        if(!M) continue;
        
        dim3 grid(ceil_divide(problem.n, 16), ceil_divide(M, 16));
        v2_shared_gemm_kernel<<<grid, dim3(16, 16), 0, stream>>>(problem.x, problem.w, problem.z, rowStart, M, problem.k, problem.n, g);
        
        cudaError_t error = check_kernel_launch();
        
        if(error!=cudaSuccess) return error;
        
        bias_relu_kernel<<<ceil_divide(M * problem.n, 256), 256, 0, stream>>>(problem.z, problem.bias, problem.y, rowStart, M, problem.n, g);
        
        error =check_kernel_launch();
        
        if(error != cudaSuccess) return error;
    }
    return cudaSuccess;
}

// V3 - 2/4 rows per thread select karo, phir alag bias/ReLU.
cudaError_t launch_v3(const GroupedGemmProblem& problem, cudaStream_t stream) {
    for(int g=0;g<problem.groups; ++g) {
        int rowStart=problem.h_row_offsets[g],M=problem.h_row_offsets[g + 1] - rowStart;
        if(!M) continue;

       
        
        bool use4=should_use_four_rows(problem, M);

        dim3 grid(ceil_divide(problem.n, 16), ceil_divide(M, use4 ? 32 : 16));

        if(use4)
            v3_v4_register_tiled_kernel<4, false><<<grid, dim3(16, 8), 0, stream>>>(problem.x, problem.w, problem.bias, problem.z, rowStart, M, problem.k, problem.n, g);
        else
            v3_v4_register_tiled_kernel<2, false><<<grid, dim3(16, 8), 0, stream>>>(problem.x, problem.w, problem.bias, problem.z, rowStart, M, problem.k, problem.n, g);
        
            cudaError_t error = check_kernel_launch();
        
        if(error !=cudaSuccess) return error;
        
        bias_relu_kernel<<<ceil_divide(M * problem.n, 256), 256, 0, stream>>>(problem.z, problem.bias, problem.y, rowStart, M, problem.n, g);
        error =check_kernel_launch();

        if(error!= cudaSuccess) return error;
    }
    return cudaSuccess;
}

// V4 - ek launch per group.
cudaError_t launch_v4(const GroupedGemmProblem& problem, cudaStream_t stream) {

    for(int g=0; g< problem.groups; ++g) 
    {
        int rowStart = problem.h_row_offsets[g],
            
        M = problem.h_row_offsets[g + 1] - rowStart;
        
        if(!M) continue;
    
        bool use4= should_use_four_rows(problem, M);
        
        dim3 grid(ceil_divide(problem.n, 16), ceil_divide(M, use4 ? 32 : 16));
        
        if(use4)
            v3_v4_register_tiled_kernel<4, true><<<grid, dim3(16, 8), 0, stream>>>(problem.x, problem.w, problem.bias, problem.y, rowStart, M, problem.k, problem.n, g);
        else
            v3_v4_register_tiled_kernel<2, true><<<grid, dim3(16, 8), 0, stream>>>(problem.x, problem.w, problem.bias, problem.y, rowStart, M, problem.k, problem.n, g);
        
        cudaError_t error = check_kernel_launch();

        
        if(error != cudaSuccess) return error;
    }
    return cudaSuccess;
}

// V5 - ek hi fused kernel launch.

cudaError_t launch_v5(const GroupedGemmProblem& problem, cudaStream_t stream) {
    
    if(problem.total_rows == 0) return cudaSuccess;
    
    int maxM = 0;

    for(int g = 0; g < problem.groups; ++g)
     {
        int M = problem.h_row_offsets[g + 1] - problem.h_row_offsets[g];
        
        if(M > maxM) maxM = M;
    }

    if(!maxM) return cudaSuccess;

    bool use32 = problem.groups <= 128 && problem.n >= 128 && problem.k >= 128 && problem.k <= 256 && maxM >= 16 && maxM <= 128;
    bool use64 = (maxM >= 64 && problem.n >= 128 && problem.k >= 128) || (maxM >= 256 && problem.n >= 1024);
    
    if(use32) {

        dim3 grid(ceil_divide(problem.n, 16), ceil_divide(maxM, 32), problem.groups);
        v5_grouped_register_tiled_kernel<4><<<grid, dim3(16, 8), 0, stream>>>(problem.x, problem.w, problem.bias, problem.y, problem.d_row_offsets, problem.k, problem.n);
    } 

    else if(use64) {

        dim3 grid(ceil_divide(problem.n, 64), ceil_divide(maxM, 64), problem.groups);
        v5_grouped_64x64_kernel<<<grid, 256, 0, stream>>>(problem.x, problem.w, problem.bias, problem.y, problem.d_row_offsets, problem.k, problem.n);
    } 
    else {
        dim3 grid(ceil_divide(problem.n, 16), ceil_divide(maxM, 16), problem.groups);
        v5_grouped_register_tiled_kernel<2><<<grid, dim3(16, 8), 0, stream>>>(problem.x, problem.w, problem.bias, problem.y, problem.d_row_offsets, problem.k, problem.n);
    }

    return check_kernel_launch();
}

//BONUS - used DSA concepts binary search and prefix sum to launch only useful CTA.

cudaError_t launch_bonus(const GroupedGemmProblem& problem, cudaStream_t stream) 
{
    if(problem.total_rows == 0) return cudaSuccess;

    int maxM =0;

    for(int g=0;g <problem.groups;++g){
        int rows= problem.h_row_offsets[g+1]- problem.h_row_offsets[g];
        if(rows>maxM)maxM =rows;
    }

    if(!maxM) return cudaSuccess;

    
    bool use32= problem.groups <= 128 && problem.n >= 128 && problem.k >= 128 &&problem.k <= 256 && maxM >= 16 && maxM <= 128;
    
    bool use64 =(maxM>=64&& problem.n>= 128&& problem.k>= 128) || (maxM>= 256&& problem.n>= 1024);
    
    int BM =use32 ? 32 :(use64? 64 : 16);
    
    int BN =use64 && !use32 ? 64 : 16;

   

    BonusTileSchedule schedule = {};
    
    schedule.G = problem.groups;
    
    schedule.nTiles = ceil_divide(problem.n, BN);
    
    for(int g = 0; g < problem.groups; ++g) 
    {
        int M = problem.h_row_offsets[g + 1] - problem.h_row_offsets[g];
        
        int blocks = ceil_divide(M, BM) * schedule.nTiles;
        
        schedule.prefix[g + 1] = schedule.prefix[g] + blocks;
    }

    
    int totalBlocks = schedule.prefix[problem.groups];
    if(!totalBlocks) return cudaSuccess;
    dim3 grid1D(totalBlocks);

    if(use32) {

        bonus_compact_register_tiled_kernel<4><<<grid1D, dim3(16, 8), 0, stream>>>(problem.x, problem.w, problem.bias, problem.y, problem.d_row_offsets,problem.k, problem.n, schedule);
    } 

    else if(use64)
    {
        bonus_compact_64x64_kernel<<<grid1D, 256, 0, stream>>>(problem.x, problem.w, problem.bias, problem.y, problem.d_row_offsets,problem.k, problem.n, schedule);
    }
    else
    {
        bonus_compact_register_tiled_kernel<2><<<grid1D, dim3(16, 8), 0, stream>>>(problem.x, problem.w, problem.bias, problem.y, problem.d_row_offsets,problem.k, problem.n, schedule);
    }
    return check_kernel_launch();
}
