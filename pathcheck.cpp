// Independent path census. Compile with c++ -std=c++17 -O3 pathcheck.cpp -o pathcheck
// Assumes only the elementary shortest-word restrictions of 023, Lemma 9.3.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>
using namespace std;

// If heights differ by >1 the letters commute. Maintain a reduced word.
string reduce_path(const string &w){
    string a;
    for(char c:w){
        int i=int(a.size())-1;
        while(i>=0 && abs(c-a[i])>1) --i;
        if(i>=0 && c==a[i]) a.erase(i,1);
        else a.push_back(c);
    }
    return a;
}
string subst(string w,const string &p){ for(char &c:w)c=p[c-'a'];return w; }
array<string,3> key(const string &w){
    // Sort the commuting a,c blocks to make the three normal forms canonical.
    auto canon=[](string a){
        a=reduce_path(a);
        for(size_t i=1;i<a.size();i++) if(a[i-1]=='c'&&a[i]=='a')swap(a[i-1],a[i]);
        return a;
    };
    return {canon(w),canon(subst(w,"bac")),canon(subst(w,"cab"))};
}
map<array<string,3>,vector<string>> classes;
void visit(string w){
    classes[key(w)].push_back(w);
    if(w.size()<15) for(char x:string("abc")) if(w.empty()||w.back()!=x)visit(w+x);
}
void three(){
    visit("");
    string u="abacababcb",w=u+subst(u,"cab")+subst(u,"bca");
    set<string> exp,obs;
    for(int k=0;k<30;k++){
        string p="abc";
        do{exp.insert(subst(w,p));}while(next_permutation(p.begin(),p.end()));
        rotate(w.begin(),w.begin()+1,w.end());
    }
    int count=0;
    for(auto &z:classes){
        auto &C=z.second;count+=C.size();
        if(C.size()==1)continue;
        assert(C.size()==2);
        for(auto &a:C)for(auto &b:C)if(a!=b){
            assert(a.size()==15&&b.size()==15&&a[0]!=b[0]);
            obs.insert(a+string(b.rbegin(),b.rend()));
        }
    }
    assert(obs==exp&&obs.size()==60&&count==98302);
    int n=0;for(auto &r:obs)n+=(r[0]==r[2]);
    cout<<"N=3: "<<count<<" words, "<<obs.size()<<" oriented shortest relators, "<<n<<" start with aba up to renaming."<<endl;
    classes.clear();
}
int n,l,q; // length, multiplicity of least frequent letter a, number of free cancellations
vector<int> gaps,pattern,stk;
long long tried[8],survive[8];
// Each matched pair has a distinct ID. Test a prospective colour class B of IDs
// by collapsing the remaining IDs to c. Store the constraints in small bit masks.
int bad[16]; vector<int> good[16]; int chosen[8];
void partition_ids(int mask,int b){
    if(!mask){
        if(b<4)return;
        tried[b]++;
        string w(n,'a');
        for(int i=0;i<n;i++)if(pattern[i]>=0){
            for(int h=1;h<b;h++)if(chosen[h]&(1<<pattern[i]))w[i]=char('a'+h);
        }
        string p=string("abcdefg").substr(0,b);
        do{ if(!reduce_path(subst(w,p)).empty())return; }while(next_permutation(p.begin(),p.end()));
        survive[b]++;cout<<"unexpected survivor "<<w<<endl;return;
    }
    if(b>=8)return;
    int i=__builtin_ctz(mask);
    for(int s:good[i]) if((mask&s)==s){chosen[b]=s;partition_ids(mask^s,b+1);}
}
void examine(){
    for(int i=0;i<q;i++){bad[i]=0;good[i].clear();}
    for(int j=1;j<n;j++){
        int a=pattern[j-1],b=pattern[j];
        if(a>=0&&b>=0){bad[a]|=1<<b;bad[b]|=1<<a;}
    }
    // A push matching the current top would be a pop. Forbid it even across a gap.
    int top[16],d=0;
    for(int a:pattern)if(a>=0){
        if(d&&top[d-1]==a)d--;
        else{
            if(d){int b=top[d-1];bad[a]|=1<<b;bad[b]|=1<<a;}
            top[d++]=a;
        }
    }
    assert(d==0);
    for(int s=1;s<(1<<q);s++){
        int t=__builtin_popcount(s);
        if(t<l/2||t>q-l)continue; // need at least two more classes
        bool ok=true;
        for(int z=s;z;z&=z-1)if(bad[__builtin_ctz(z)]&s){ok=false;break;}
        if(!ok)continue;
        string w;
        for(int x:pattern)w+=x<0?'a':((s>>x)&1?'b':'c');
        if(!reduce_path(w).empty()||!reduce_path(subst(w,"bac")).empty()||
           !reduce_path(subst(w,"cab")).empty())continue;
        good[__builtin_ctz(s)].push_back(s);
    }
    partition_ids((1<<q)-1,1);
}
void walks(int h,int next){
    if(h==l){if(next==q&&stk.empty())examine();return;}
    // Within each gap the original word is reduced: some pops followed by pushes.
    auto old=stk;int len=pattern.size();
    for(int pop=0;pop<=min(gaps[h],int(old.size()));pop++){
        int end=next+gaps[h]-pop;
        if(end>q)continue;
        pattern.push_back(-1);
        for(int i=0;i<pop;i++){pattern.push_back(stk.back());stk.pop_back();}
        for(int i=next;i<end;i++){pattern.push_back(i);stk.push_back(i);}
        walks(h+1,end);
        stk=old;pattern.resize(len);
    }
}
void lengths(int left){
    if(int(gaps.size())==l){
        if(left)return;
        auto z=gaps;
        for(int r=0;r<2;r++){
            for(int i=0;i<l;i++){
                if(z<gaps)return;
                rotate(z.begin(),z.begin()+1,z.end());
            }
            reverse(z.begin(),z.end());
        }
        walks(0,0);return;
    }
    for(int i=1;i<=left-(l-int(gaps.size())-1);i++){
        gaps.push_back(i);lengths(left-i);gaps.pop_back();
    }
}
int main(){
    three();
    for(n=16;n<=30;n+=2){
        fill(tried,tried+8,0);fill(survive,survive+8,0);
        for(l=4;4*l<=n;l+=2){q=(n-l)/2;lengths(n-l);}
        cout<<n<<" candidates on 4,5,6,7 letters:";
        for(int m=4;m<=7;m++){cout<<" "<<tried[m];assert(!survive[m]);}
        cout<<", survivors 0"<<endl;
    }
}
