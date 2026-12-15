// Optional CPU acceleration for the Python experiment. No format code.
// Packed signed int8 matrix multiply. Each ZA tile holds 16x16 int32 sums.
#include <stdint.h>
#include <stdlib.h>
#include <dispatch/dispatch.h>
#include <arm_sme.h>
#include <arm_neon.h>
#include "integer.h"

__arm_new("za") __arm_locally_streaming
static void product(const B *a,const B *b,I *c,int m,int n,int k){
  if(svcntb()!=64)__builtin_trap();
  svbool_t p=svptrue_b8();
  for(int j=0;j<n;j+=32){
    for(int i=0;i<m;i+=32){
      svzero_za();
      const B *x=a+i*k,*y=b+j*k;
      for(int t=0;t<k*16;t+=64){
        svint8_t x0=svld1_s8(p,x+t),x1=svld1_s8(p,x+t+16*k);
        svint8_t y0=svld1_s8(p,y+t),y1=svld1_s8(p,y+t+16*k);
        svmopa_za32_s8_m(0,p,p,x0,y0);
        svmopa_za32_s8_m(1,p,p,x0,y1);
        svmopa_za32_s8_m(2,p,p,x1,y0);
        svmopa_za32_s8_m(3,p,p,x1,y1);
      }
      for(int r=0;r<16;r++){
        I *dst=c+(i+r)*n+j;
        svst1_hor_za32(0,r,p,dst);
        svst1_hor_za32(1,r,p,dst+16);
        svst1_hor_za32(2,r,p,dst+16*n);
        svst1_hor_za32(3,r,p,dst+16*n+16);
      }
    }
  }
}
static inline dispatch_queue_t queue(void){
  return dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
}
void projection(const I *x,const B *packed,const I *scale,I *out,int rows,int cols,int width){
  int m=(rows+31)&~31,n=(cols+31)&~31;
  B *a=calloc(m,width);
  I *peak=malloc(rows*sizeof(I));
  I *dot=malloc(m*n*sizeof(I));
  for(int i=0;i<rows;i++){
    const I *v=x+i*width;
    I p=1;
    for(int k=0;k<width;k++)if(abs(v[k])>p)p=abs(v[k]);
    peak[i]=p;
    for(int k=0;k<width;k++)a[(i&~15)*width+(k/4)*64+(i%16)*4+k%4]=divr((L)v[k]*127,p);
  }
  product(a,packed,dot,m,n,width);
  int lanes=rows*cols>=65536?8:1;
  dispatch_apply(lanes,queue(),^(size_t z){
    for(int i=z;i<rows;i+=lanes){
      for(int j=0;j<cols;j++){
        L v=divr((L)dot[i*n+j]*scale[j],127*256);
        out[i*cols+j]=clip(divr(v*peak[i],65536));
      }
    }
  });
  free(dot);free(peak);free(a);
}

void attend(const I *q,const I *k,const I *v,I *out,const I *lut,
            int rows,int heads,int groups,int d,int start,int window,int pins,
            const I *sinks){
  int stride=groups*d;
  dispatch_apply(8,queue(),^(size_t z){
    I weights[2048];
    for(int idx=z;idx<rows*heads;idx+=8){
      int end=start+idx/heads+1,first=end>window?end-window:0;
      int col=(idx%heads)/(heads/groups)*d;
      const I *a=q+idx*d;
      I high=-INT32_MAX;
      for(int t=first;t<end;t++){
        const I *b=t-first>=pins?k+t*stride+col:sinks?sinks+((idx/heads)*pins+t-first)*stride+col:k+(t-first)*stride+col;
        int64x2_t sum=vdupq_n_s64(0),sum2=sum;
        for(int c=0;c<d;c+=4){
          int32x4_t u=vld1q_s32(a+c),w=vld1q_s32(b+c);
          sum=vmlal_s32(sum,vget_low_s32(u),vget_low_s32(w));
          sum2=vmlal_high_s32(sum2,u,w);
        }
        I s=clip(divr(vaddvq_s64(vaddq_s64(sum,sum2)),d==64?524288:370728));
        weights[t-first]=s;
        if(s>high)high=s;
      }
      L total=0;
      for(int t=0;t<end-first;t++){
        weights[t]=ex(lut,(L)high-weights[t]);
        total+=weights[t];
      }
      for(int i=0;i<d;i+=16){
        int64x2_t sums[8]={0};
        for(int t=first;t<end;t++){
          const I *b=v+(t-first<pins?t-first:t)*stride+col+i;
          I w=weights[t-first];
          #pragma clang loop unroll(full)
          for(int c=0;c<8;c++)sums[c]=vmlal_n_s32(sums[c],vld1_s32(b+c*2),w);
        }
        for(int c=0;c<16;c++)out[idx*d+i+c]=clip(divr(sums[c/2][c%2],total));
      }
    }
  });
}
