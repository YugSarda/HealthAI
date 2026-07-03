#include<bits/stdc++.h>
using namespace std;

bool f(long long maxc,vector<int>&a,vector<int>&b,int k){
    long long need=0;
    for(int i=0;i<a.size();i++){
      long long needed=1LL*maxc*a[i];
      if(needed>b[i]){
        need+=(needed-b[i]);
      }
  if(need>k) return false;
    }
    return true;
}
int main()
{
    int n,k;
    cin>>n>>k;
    vector<int> a(n),b(n);
    for(int i=0;i<n;i++){
        cin>>a[i];
    }
    for(int i=0;i<n;i++){
        cin>>b[i];
    }
    long long low=0;
  
    long long high=1e9;
    long long ans=high;
    while(low<=high){
        long long mid=low+(high-low)/2;
        if(f(mid,a,b,k)){
            ans=mid;
            low=mid+1;
        }else{
            high=mid-1;
        }
    }
    cout<<ans<<endl;
    return 0;
}