function [LH] = LHS(xlower,xupper,n)
% Latin Hypercube Sampling
% Define the dimension of the problem
xdim =length(xlower);
rannum=rand(n,xdim);
LH=zeros(xdim,n);
for i=1: xdim
    % Random permutation for picking integer random number within the range
    index=randperm(n)';
    LH_rannum =(index-rannum(:,i))/n;
    LH(i,:) = xlower(i) + LH_rannum.* (xupper(i)-xlower(i));
end
