/* Order-zero byte rANS. Alphabet totals 4096, state is renormalized at 2^23. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#define L (1u<<23)
size_t encode(const uint8_t *in, size_t n, uint8_t *out) {
    size_t count[256]={0};
    uint16_t freq[256], start[256];
    for (size_t i=0;i<n;i++) count[in[i]]++;
    unsigned distinct=0, best=0, total=0;
    for (unsigned s=0;s<256;s++) {
        distinct += count[s]!=0;
        if(count[s]>count[best]) best=s;
    }
    for (unsigned s=0;s<256;s++) {
        freq[s]=count[s] ? 1+(4096-distinct)*count[s]/n : 0;
        total+=freq[s];
    }
    freq[best]+=4096-total;
    unsigned offset=0;
    for(unsigned s=0;s<256;s++) {
        start[s]=offset; offset+=freq[s];
        out[2*s]=freq[s]&255; out[2*s+1]=freq[s]>>8;
    }
    uint32_t x=L;
    size_t pos=512;
    for(size_t i=n;i>0;i--) {
        unsigned s=in[i-1], f=freq[s];
        while(x>=((L>>12)<<8)*f) { out[pos++]=(uint8_t)x; x>>=8; }
        x=(x/f)*4096+x%f+start[s];
    }
    for(unsigned j=0;j<4;j++) out[pos++]=(uint8_t)(x>>(8*j));
    return pos;
}
int decode(const uint8_t *in, size_t m, uint8_t *out, size_t n) {
    if(m<516) return 0;
    uint16_t freq[256], start[256];
    uint8_t symbols[4096];
    unsigned offset=0;
    for(unsigned s=0;s<256;s++) {
        freq[s]=in[2*s]+256u*in[2*s+1]; start[s]=offset;
        if(offset+freq[s]>4096) return 0;
        memset(symbols+offset,s,freq[s]); offset+=freq[s];
    }
    if(offset!=4096) return 0;
    size_t pos=m-4;
    uint32_t x=0;
    for(unsigned j=0;j<4;j++) x|=(uint32_t)in[pos+j]<<(8*j);
    for(size_t i=0;i<n;i++) {
        unsigned slot=x&4095,s=symbols[slot];
        out[i]=s; x=freq[s]*(x>>12)+slot-start[s];
        while(x<L) { if(pos<=512) return 0; x=(x<<8)|in[--pos]; }
    }
    return pos==512 && x==L;
}
