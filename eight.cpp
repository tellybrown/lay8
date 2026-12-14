#include <cstdint>
#include <algorithm>
#include <cstring>
using B=uint8_t;
template<int W> int encode(const B* a,int n,B* p){
 const int shift=W==1?3:7, mask=W==1?15:255;
 int hist[256]={}, id[256], count[8]={},start[8];
 auto val=[&](int i){return W==1?int(a[i]):a[2*i]+256*a[2*i+1];};
 for(int i=0;i<n;i++) ++hist[(val(i)>>shift)&mask];
 std::fill(id,id+256,7);
 count[7]=n;
 int size=7+(3*n+7)/8;
 for(int k=0;k<7;k++){
   int e=int(std::max_element(hist,hist+mask+1)-hist);
   p[k]=B(e); id[e]=k; count[k]=hist[e]; count[7]-=hist[e]; hist[e]=-1;
   start[k]=size; size+=(count[k]*W+1)/2;
 }
 start[7]=size;size+=count[7]*W;
 if(size>=n*W)return 0;
 int off[8]={};unsigned bits=0;int used=0,j=7;
 for(int i=0;i<n;i++){
   int v=val(i),k=id[(v>>shift)&mask],t=off[k]++;
   bits|=k<<used; used+=3;
   if(used>=8){p[j++]=B(bits);bits>>=8;used-=8;}
   B* q=p+start[k];
   if(k==7){memcpy(q+t*W,a+i*W,W);continue;}
   int r=(v&((1<<shift)-1))|((v>>(8*W-1))<<shift);
   if(W==2)q[t]=B(r);
   else if(t&1)q[t/2]|=B(r<<4);else q[t/2]=B(r);
 }
 if(used)p[j]=B(bits);
 return size;
}
template<int W> int decode(const B* p,int size,B* a,int n,B* ids){
 int count[8]={}, start[8],off[8]={},j=7,used=0; unsigned bits=0;
 if(size<7+(3*n+7)/8)return 0;
 for(int i=0;i<n;i++){
   if(used<3){bits|=unsigned(p[j++])<<used;used+=8;}
   ids[i]=B(bits&7);count[ids[i]]++;bits>>=3;used-=3;
 }
 for(int k=0;k<7;k++){start[k]=j;j+=(count[k]*W+1)/2;}
 start[7]=j;if(j+count[7]*W!=size)return 0;
 for(int i=0;i<n;i++){
   int k=ids[i],t=off[k]++;auto q=p+start[k];
   if(k==7){memcpy(a+i*W,q+t*W,W);continue;}
   if(W==1){int r=(q[t/2]>>(4*(t&1)))&15;a[i]=B((r&7)|(p[k]<<3)|((r&8)<<4));}
   else {a[2*i]=q[t]&127|((p[k]&1)<<7);a[2*i+1]=(q[t]&128)|(p[k]>>1);}
 }
 return 1;
}
extern "C"  int pack8(const B*a,int n,B*p,int w){
 return w==1?encode<1>(a,n,p):encode<2>(a,n,p);
}
extern "C"  int unpack8(const B*p,int s,B*a,int n,B*ids,int w){
 return w==1?decode<1>(p,s,a,n,ids):decode<2>(p,s,a,n,ids);
}
