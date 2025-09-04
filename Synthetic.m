function [Qo] = Synthetic(states,parm,Precip,PET,nda,flow_err)
    
    Qo = zeros(nda, 1);

    for i=1:nda
        
        [states, Q] = sacrun(parm,states,Precip(((i-1)*4+1):((i-1)*4+4)),...
            PET(((i-1)*4+1):((i-1)*4+4)),1);
        
        Qo(i) = Q;
    end
    
    %add noise to synthetic observations
    Qo=Qo+Qo.*rand(length(Precip)/4,1)*flow_err;
        
end
