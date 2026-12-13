// Included inside namespace fieldsplit, before cached_inverse.hpp (HIP builds only).
//
// Batched inverse from an existing pivoted LU (hipblasDgetrfBatched output): solves
// L U X = P, one wave per 16 columns, with FP64 MFMA updates. It replaces
// hipblasDgetriBatched for composite-HDG blocks up to maxMfmaInverse rows on GPUs with FP64
// MFMA (gfx90a, gfx94x, gfx950). The CNS5air block sizes have compile-time extents; other
// sizes use the same kernel with a runtime extent and the tile count as template argument. The forward pass skips leading panels that are exactly zero in
// the permuted identity, so the result matches a dense triangular solve up to rounding.
#pragma once
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <utility>

constexpr int maxMfmaInverse=288;   // 18 tiles of 16 rows
// NC > 0: compile-time extent NC (TILES = ceil(NC/16)); NC == 0: runtime extent n <= 16*TILES.
template<int NC,int TILES> __global__ __launch_bounds__(64,1)
void compositeMfmaInverse(const double* lu,const int* pivots,double* out,int n) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx90a__) || defined(__gfx940__) || \
    defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__))
  using Fragment=double __attribute__((ext_vector_type(4)));
  static_assert(NC==0 || TILES==(NC+15)/16);
  constexpr int Tiles=TILES;
  const int N=NC>0?NC:n;
  __shared__ int firstNonzero;
  __shared__ int permutation[16*TILES];
  __shared__ double diagonalRhs[256];
  const int lane=threadIdx.x,e=blockIdx.y,row=lane%16,colbase=16*blockIdx.x;
  for(int r=lane;r<N;r+=64)permutation[r]=r;
  __syncthreads();
  if(lane==0) {
    for(int r=0;r<N;++r) {   // hipBLAS pivots are 1-based row interchanges
      const int p=pivots[size_t(e)*N+r]-1;
      const int old=permutation[r];permutation[r]=permutation[p];permutation[p]=old;
    }
    int first=N;
    for(int r=0;r<N;++r)if(permutation[r]>=colbase && permutation[r]<colbase+16)first=first<r?first:r;
    firstNonzero=first/16;
  }
  __syncthreads();
  Fragment x[Tiles];
  #pragma unroll
  for(int t=0;t<Tiles;++t) {
    #pragma unroll
    for(int i=0;i<4;++i) {
      const int r=16*t+row,c=colbase+lane/16+4*i;
      x[t][i]=(r<N && c<N && permutation[r]==c)?1.:0.;
    }
  }
  const double* matrix=lu+size_t(e)*N*N;
  // pass 0: forward substitution with unit L; pass 1: back substitution with U.
  for(int pass=0;pass<2;++pass)for(int panel=0;panel<Tiles;++panel) {
    if(!pass && panel<firstNonzero)continue;
    const int tile=pass?Tiles-1-panel:panel,first=16*tile;
    Fragment d={};
    #pragma unroll
    for(int t=0;t<Tiles;++t)if(t==tile)d=x[t];
    for(int step=0;step<16;++step) {
      const int j=pass?15-step:step;
      if(first+j<N) {
        const double a=first+row<N?matrix[first+row+N*(first+j)]:0.;
        #pragma unroll
        for(int i=0;i<4;++i) {
          double pivot=d[i];
          if(pass && row==j)pivot/=a;
          pivot=__shfl(pivot,j,16);
          if(pass && row==j)d[i]=pivot;
          else if(pass?row<j:row>j)d[i]-=a*pivot;
        }
      }
    }
    #pragma unroll
    for(int i=0;i<4;++i)diagonalRhs[row+16*(lane/16+4*i)]=d[i];
    __syncthreads();
    #pragma unroll
    for(int t=0;t<Tiles;++t) {
      if(t==tile)x[t]=d;
      else if(pass?t<tile:t>tile) {
        #pragma unroll
        for(int base=0;base<16;base+=4) {
          const int k=base+lane/16,r=16*t+row;
          const double a=-diagonalRhs[k+16*row];
          const double b=(r<N && first+k<N)?matrix[r+N*(first+k)]:0.;
          x[t]=__builtin_amdgcn_mfma_f64_16x16x4f64(a,b,x[t],0,0,0);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for(int t=0;t<Tiles;++t) {
    #pragma unroll
    for(int i=0;i<4;++i) {
      const int r=16*t+row,c=colbase+lane/16+4*i;
      if(r<N && c<N)out[size_t(e)*N*N+r+N*c]=x[t][i];
    }
  }
#endif
}

// True when the current device executes FP64 MFMA (CDNA2/CDNA3 and later).
// Resolved for the active device on every call (cached per device ordinal): in a build
// for several GPU targets the kernel body is empty on targets without FP64 MFMA, so an
// answer cached from another device could skip the getri fallback.
inline bool compositeMfmaDevice() {
  int device=0;
  if(hipGetDevice(&device)!=hipSuccess)return false;
  constexpr int cached=64;
  static std::atomic<signed char> known[cached]={};   // 0 unknown, 1 yes, -1 no
  if(device>=0 && device<cached){const signed char v=known[device].load(std::memory_order_relaxed);if(v)return v>0;}
  hipDeviceProp_t prop{};
  bool value=false;
  if(hipGetDeviceProperties(&prop,device)==hipSuccess)
    for(const char* arch:{"gfx90a","gfx940","gfx941","gfx942","gfx950"})
      if(std::strncmp(prop.gcnArchName,arch,std::strlen(arch))==0)value=true;
  if(device>=0 && device<cached)known[device].store(value?1:-1,std::memory_order_relaxed);
  return value;
}

template<int N> inline void compositeMfmaInverseShape(const double* lu,const int* pivots,double* out,int count,hipStream_t stream) {
  compositeMfmaInverse<N,(N+15)/16><<<dim3((N+15)/16,count),64,0,stream>>>(lu,pivots,out,N);
}
template<int TILES> inline void compositeMfmaInverseTiles(const double* lu,const int* pivots,double* out,int n,int count,hipStream_t stream) {
  compositeMfmaInverse<0,TILES><<<dim3(TILES,count),64,0,stream>>>(lu,pivots,out,n);
}
template<int... T> inline void compositeMfmaInverseRuntime(const double* lu,const int* pivots,double* out,int n,int count,hipStream_t stream,
                                                           std::integer_sequence<int,T...>) {
  const int tiles=(n+15)/16;
  ((tiles==T+1 ? (compositeMfmaInverseTiles<T+1>(lu,pivots,out,n,count,stream),0) : 0),...);
}
// Inverts count contiguous n x n LU factors (column-major, stride n*n) into out.
// Returns false, without launching, for sizes or devices this kernel does not cover.
inline bool compositeMfmaInverse(const double* lu,const int* pivots,double* out,int n,int count,hipStream_t stream) {
  if(count<1 || !compositeMfmaDevice())return false;
  switch(n) {   // CNS5air block sizes: 3D Q, AS, AF, BF; 2D Q, AF=AS, BF
    case 54: compositeMfmaInverseShape<54>(lu,pivots,out,count,stream);break;
    case 108:compositeMfmaInverseShape<108>(lu,pivots,out,count,stream);break;
    case 135:compositeMfmaInverseShape<135>(lu,pivots,out,count,stream);break;
    case 270:compositeMfmaInverseShape<270>(lu,pivots,out,count,stream);break;
    case 12: compositeMfmaInverseShape<12>(lu,pivots,out,count,stream);break;
    case 36: compositeMfmaInverseShape<36>(lu,pivots,out,count,stream);break;
    case 48: compositeMfmaInverseShape<48>(lu,pivots,out,count,stream);break;
    default:
      if(n<1 || n>maxMfmaInverse)return false;
      compositeMfmaInverseRuntime(lu,pivots,out,n,count,stream,std::make_integer_sequence<int,maxMfmaInverse/16>{});
  }
  if(hipGetLastError()!=hipSuccess)throw std::runtime_error("composite MFMA inverse launch failed");
  return true;
}
