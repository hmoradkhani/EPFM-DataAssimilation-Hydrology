function [Omega Qdist Obst]=weight(Qdist,Obs,Err,Err2,MinVar)

%calculate the variance of the observation
Rk=Err*Obs; 

%allow a minimum variance of 1 due to heteroschadastic assumption
if Rk<MinVar; Rk=MinVar; end

%add normally distributed noise to the observations and prediction
Obst=repmat(Obs,1,length(Qdist))+Obs*Err*randn(1,length(Qdist));
Qdist=Qdist+Err2*Qdist.*randn(1,length(Qdist));

%calculate error between prediction and observations
Aux=(Qdist-Obst);

%calculate the likelihood of all particles
L=exp(-(Aux.^2)/(2*Rk^2))/(sqrt(2*pi)*abs(Rk));

%normalize the likelihood to find the weight
Omega=L/sum(L);  % 1 x nSample

Omega=Omega';    % nSample x 1

end
