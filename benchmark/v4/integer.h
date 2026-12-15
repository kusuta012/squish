#pragma once
#include <stdint.h>
#include <stdlib.h>
typedef int32_t I;
typedef int64_t L;
typedef int8_t B;
static inline L divr(L x,L d){return x<0?-((-x+d/2)/d):(x+d/2)/d;}
static inline I clip(L x){return x>INT32_MAX?INT32_MAX:x<-INT32_MAX?-INT32_MAX:x;}
static inline I ex(const I *lut,L z){
  if(z>=1048576)return lut[4096];
  int i=z>>8;
  return lut[i]+divr((lut[i+1]-lut[i])*(z&255),256);
}

// Each observation stores prefix, target weight and total before reserving
// one count per vocabulary entry. Bias update uses only the previous row.
void intervals(I *x,const I *target,I *bias,const I *lut,L *out,
               int rows,int cols,int rate){
    I *w=malloc(sizeof(I)*cols);
    for(int i=0;i<rows;i++){
        const I *row=x+i*cols;
        I high=-INT32_MAX;
        for(int j=0;j<cols;j++){
            I v=rate?clip((L)row[j]+bias[j]):row[j];
            if(rate)x[i*cols+j]=v; // retain for offline ideal loss only
            w[j]=v;
            if(v>high)high=v;
        }
        L total=0,before=0;
        for(int j=0;j<cols;j++){
            I t=ex(lut,(L)high-w[j]);
            total+=t;
            if(j<target[i])before+=t;
            w[j]=t;
        }
        out[i*3]=before;
        out[i*3+1]=w[target[i]];
        out[i*3+2]=total;
        if(rate){
            L threshold=(total/2+rate-1)/rate;
            for(int j=0;j<cols;j++){
                if(w[j]>=threshold || j==target[i]){
                    I b=bias[j]+(j==target[i]?rate:0)-divr((L)w[j]*rate,total);
                    bias[j]=b>131072?131072:b< -131072?-131072:b;
                }
            }
        }
    }
    free(w);
}

// Shared bias in lockstep. Rows arrive in groups, one row per stream at the
// same step. Every row of a group is scored with the bias as it stood before
// the group, then the updates apply in row order. group=1 equals intervals().
void lockstep(I *x,const I *target,I *bias,const I *lut,L *out,
              int rows,int cols,int rate,int group){
    I *w=malloc(sizeof(I)*cols*group);
    L *sum=malloc(sizeof(L)*group);
    for(int g=0;g<rows;g+=group){
        int n=rows-g<group?rows-g:group;
        for(int s=0;s<n;s++){
            int i=g+s;
            I *ws=w+(L)s*cols,high=-INT32_MAX;
            for(int j=0;j<cols;j++){
                I v=clip((L)x[(L)i*cols+j]+bias[j]);
                x[(L)i*cols+j]=v;
                ws[j]=v;
                if(v>high)high=v;
            }
            L total=0,before=0;
            for(int j=0;j<cols;j++){
                I t=ex(lut,(L)high-ws[j]);
                total+=t;
                if(j<target[i])before+=t;
                ws[j]=t;
            }
            out[i*3]=before;
            out[i*3+1]=ws[target[i]];
            out[i*3+2]=total;
            sum[s]=total;
        }
        for(int s=0;s<n;s++){
            int i=g+s;
            const I *ws=w+(L)s*cols;
            L threshold=(sum[s]/2+rate-1)/rate;
            for(int j=0;j<cols;j++){
                if(ws[j]>=threshold || j==target[i]){
                    I b=bias[j]+(j==target[i]?rate:0)-divr((L)ws[j]*rate,sum[s]);
                    bias[j]=b>131072?131072:b< -131072?-131072:b;
                }
            }
        }
    }
    free(sum);
    free(w);
}
