#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// Two images, 64 rows per view, 136 columns and 128 channels at 1/4 resolution.
#define W 136
#define D 128
#define R 128
kernel void pack(global const float *src,global half *dst){
 int c=get_global_id(0),p=get_global_id(1),v=p/(64*W);
 dst[p*D+c]=convert_half(src[(v*D+c)*64*W+p%(64*W)]);
}
kernel void unpack(global const half *src,global float *dst){
 int c=get_global_id(0),p=get_global_id(1),v=p/(64*W);
 dst[(v*D+c)*64*W+p%(64*W)]=convert_float(src[p*D+c]);
}
kernel void norm(global const half8 *src,global half8 *dst){
 int i=get_global_id(0)*16;
 float8 s=0,sq=0;
 for(int j=0;j<16;j++){float8 v=convert_float8(src[i+j]);s+=v;sq=fma(v,v,sq);}
 float mean=(dot(s.lo,(float4)1)+dot(s.hi,(float4)1))/128.f;
 float var=(dot(sq.lo,(float4)1)+dot(sq.hi,(float4)1))/128.f-mean*mean;
 float scale=rsqrt(fmax(var,0.f)+1e-5f);
 for(int j=0;j<16;j++) dst[i+j]=convert_half8((convert_float8(src[i+j])-mean)*scale);
}
kernel void linear(global const half *x, global const half8 *weights,global const half8 *res, global half8 *dst,int index,int mode){
 int c=get_global_id(0),r=get_global_id(1)*4;
 weights+=index*(D+1)*16+c;
 half8 a=weights[D*16],b=a,d=a,e=a;
 for(int k=0;k<D;k+=4){
  half4 A=vload4(0,x+r*D+k),B=vload4(0,x+(r+1)*D+k),C=vload4(0,x+(r+2)*D+k),E=vload4(0,x+(r+3)*D+k);
  {
   half8 u=weights[(k+0)*16];
   a=fma(u,(half8)A.s0,a);b=fma(u,(half8)B.s0,b);d=fma(u,(half8)C.s0,d);e=fma(u,(half8)E.s0,e);
  }
  {
   half8 u=weights[(k+1)*16];
   a=fma(u,(half8)A.s1,a);b=fma(u,(half8)B.s1,b);d=fma(u,(half8)C.s1,d);e=fma(u,(half8)E.s1,e);
  }
  {
   half8 u=weights[(k+2)*16];
   a=fma(u,(half8)A.s2,a);b=fma(u,(half8)B.s2,b);d=fma(u,(half8)C.s2,d);e=fma(u,(half8)E.s2,e);
  }
  {
   half8 u=weights[(k+3)*16];
   a=fma(u,(half8)A.s3,a);b=fma(u,(half8)B.s3,b);d=fma(u,(half8)C.s3,d);e=fma(u,(half8)E.s3,e);
  }
 }
 int off=r*16+c;
 if(mode==1){a+=res[off];b+=res[off+16];d+=res[off+32];e+=res[off+48];}
 if(mode==2){
  a=convert_half8(convert_float8(a)*0.5f*(1.f+erf(convert_float8(a)*0.70710678f)));
  b=convert_half8(convert_float8(b)*0.5f*(1.f+erf(convert_float8(b)*0.70710678f)));
  d=convert_half8(convert_float8(d)*0.5f*(1.f+erf(convert_float8(d)*0.70710678f)));
  e=convert_half8(convert_float8(e)*0.5f*(1.f+erf(convert_float8(e)*0.70710678f)));
 }
 dst[off]=a;dst[off+16]=b;dst[off+32]=d;dst[off+48]=e;
}
kernel void transpose_k(global const half *k, global half *t){
 int c=get_global_id(0),r=get_global_id(1);
 t[(r/W*D+c)*W+r%W]=k[r*D+c];
}
kernel void bmm(global const half *x,global const half *y,global half *dst,int crossview,int is_score){
 int inner=is_score?D:W,cols=is_score?W:D;
 int c=get_global_id(0)*8,r=get_global_id(1)*4, batch=r/W;
 y+=((batch^(crossview*64))*inner*cols+c);
 x+=r*inner;
 half8 a=0,b=0,d=0,e=0;
 for(int k=0;k<inner;k+=4){
  half4 A=vload4(0,x+k),B=vload4(0,x+inner+k),C=vload4(0,x+2*inner+k),E=vload4(0,x+3*inner+k);
  {
   half8 u=vload8(0,y+(k+0)*cols);
   a=fma(u,(half8)A.s0,a);b=fma(u,(half8)B.s0,b);d=fma(u,(half8)C.s0,d);e=fma(u,(half8)E.s0,e);
  }
  {
   half8 u=vload8(0,y+(k+1)*cols);
   a=fma(u,(half8)A.s1,a);b=fma(u,(half8)B.s1,b);d=fma(u,(half8)C.s1,d);e=fma(u,(half8)E.s1,e);
  }
  {
   half8 u=vload8(0,y+(k+2)*cols);
   a=fma(u,(half8)A.s2,a);b=fma(u,(half8)B.s2,b);d=fma(u,(half8)C.s2,d);e=fma(u,(half8)E.s2,e);
  }
  {
   half8 u=vload8(0,y+(k+3)*cols);
   a=fma(u,(half8)A.s3,a);b=fma(u,(half8)B.s3,b);d=fma(u,(half8)C.s3,d);e=fma(u,(half8)E.s3,e);
  }
 }
 dst+=r*cols+c;
 vstore8(a,0,dst);vstore8(b,0,dst+cols);vstore8(d,0,dst+2*cols);vstore8(e,0,dst+3*cols);
}
kernel void probabilities(global half8 *p){
 p+=get_global_id(0)*17;
 float8 mx=-INFINITY;
 for(int i=0;i<17;i++) mx=fmax(mx,convert_float8(p[i]));
 float4 a=fmax(mx.lo,mx.hi);float2 b=fmax(a.lo,a.hi);
 float peak=fmax(b.s0,b.s1);
 float8 s=0;
 for(int i=0;i<17;i++){
   float8 y=native_exp((convert_float8(p[i])-peak)*0.088388348f);
   p[i]=convert_half8(y);s+=y;
 }
 half scale=convert_half(1.f/(dot(s.lo,(float4)1)+dot(s.hi,(float4)1)));
 for(int i=0;i<17;i++)p[i]*=scale;
}
