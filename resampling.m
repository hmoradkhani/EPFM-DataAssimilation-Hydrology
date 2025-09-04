function [i] = resampling(w)
%implement sequential importance resampling
wc = cumsum(w);             %cumulative sum of weights
mw = length(w);             %number of particles
u = ((0:mw-1)+rand(1))/mw;  %uniform cdf
i = zeros(1,mw);            %initialize indices
k=1;                        %start count at 1
for j=1:mw
    if k<=mw,
        while(wc(k)<u(j))   %compare cumulative weight and uniform cdf
            k = k+1;
        end;
        i(j)=k;             %save index which exceeds uniform cdf
    end;
end;
end
