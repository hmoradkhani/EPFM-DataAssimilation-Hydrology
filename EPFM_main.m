function [States, Params, Qdist, Weight, Index, Gamma, Succ] = EPFM_main(forcing_data, observations, initial_params)
%EPFM_MAIN Main function for Evolutionary Particle Filter with MCMC
%
% Inputs:
%   forcing_data - Structure with Precip and PET time series
%   observations - Observed streamflow time series  
%   initial_params - Structure with initial parameters and bounds
%
% Outputs:
%   States - State variables over time [nStates x nSample x nda+1]
%   Params - Parameters over time [nParams x nSample x nda+1]  
%   Qdist - Simulated discharge [nda x nSample]
%   Weight - Particle weights [nda x nSample]
%   Index - Effective sample size [nda x 1]
%   Gamma - Tuning factor [1 x nda]
%   Succ - Success rate of MCMC updates [nda x 1]

clc; clear; close all;
rng('default'); rng(1);

%% ==================== EPFM CONFIGURATION ====================
PFMCMC = 1;       % Enable PFMCMC
Analysis = 1;     % 1->synthetic; 0->real data  
Kernel = 1;       % 1->kernel density; 0->Gaussian
nSample = 100;    % Ensemble size
MinVar = 1;       % Min std for observed data
GA = 1;           % Enable Genetic Algorithm (EPFM mode)

% Error parameters
if Analysis == 0
    flow_err = 0.15;   % Error in observation
    Precip_err = 0.25; % Error in Precip ensemble
    Pet_err = 0.25;    % Error in PET ensemble  
    mod_err = 0.25;    % Model structural error
    stat_err = 0.15;   % Initial states error
else
    flow_err = 0.15;   
    Precip_err = 0.25; 
    Pet_err = 0.25;    
    mod_err = 0;       % No model error for synthetic
    stat_err = 0;      % No initial state error for synthetic
end

%% ==================== GA PARAMETERS ====================
pc = 0.9;                    % Crossover Percentage
nc = 2*round(pc*nSample/2);  % Number of Offsprings
gamma = 0;                   % Extra Range Factor for Crossover
pm = 0.1;                    % Mutation Percentage  
nm = round(pm*nSample);      % Number of Mutants
mu = 0.01;                   % Mutation Rate

%% ==================== MODEL PARAMETERS ====================
% SAC-SMA 14 parameters (synthetic case)
parm = [75; 70; 0.25; 0.035; 0.2; 85; 2.6; 335; 68; 215; 0.05; 0.01; 0.05; 0.23];

% Initial states [9 state variables]  
states = [75 10 200 1 10 200 0.5 0.5 0.5]';

%% ==================== DATA PREPARATION ====================
if Analysis == 0
    % Load real data (user should modify this section)
    nda = 1461; % Number of days
    % Load your forcing and observation data here
    % Precip, PET, Qo should be loaded
else
    % Synthetic case - load or generate data
    nda = 400;
    % Generate synthetic data using provided parameters
    % [User should implement data loading/generation]
end

%% ==================== INITIALIZATION ====================
% Initialize state matrix
States = zeros(9, nSample, nda+1);
States(:,:,1) = repmat(states, 1, nSample) + repmat(states, 1, nSample) .* randn(9, nSample) * stat_err;

% Add noise to forcing data
[Pr_pert] = lognormPerturb(Precip, Precip_err, nSample, length(Precip));
Pr_pert(Pr_pert < 0) = 0;
[Pr_pet] = normPerturb(PET, Pet_err, nSample, length(Precip));  
Pr_pet(Pr_pet < 0) = 0;

% Parameter setup
Params = zeros(14, nSample, nda+1);
Xlower = [1 1 .1 0 0 1 0 1 1 1 .01 .0001 0 .15];     % Lower bounds
Xupper = [150 150 .5 .1 .4 250 5 500 1000 1000 .25 .025 .1 .3]; % Upper bounds
Params(:,:,1) = LHS(Xlower, Xupper, nSample);

% Initialize tracking matrices
Qdist = zeros(nda, nSample);
Weight = zeros(nda, nSample);
Index = zeros(nda, 1);       % Effective sample size
Succ = zeros(nda, 1);        % MCMC success rate
Gamma = zeros(1, nda);       % Tuning factor
Gamma(1) = 0.5;
w = ones(nSample, 1) / nSample; % Initial uniform weights

% VVM parameters
Diff = zeros(nda, 1);
AbsDiff = zeros(nda, 1);
UB = zeros(nda, 1);
Lag = 100;
Tau = 0.5;

%% ==================== MAIN TIME LOOP ====================
for t = 1:nda
    
    %% Model Prediction Step
    for j = 1:nSample
        parm = Params(:,j,t);
        [States(:,j,t+1), Qdist(t,j)] = sacrun(parm, States(:,j,t), ...
            Pr_pert(((t-1)*4+1):((t-1)*4+4),j), Pr_pet(((t-1)*4+1):((t-1)*4+4),j), 1);
    end
    
    % Set negative values to zero
    for j = 1:size(States,1)
        ii = States(j,:,t+1) < 0; 
        States(j,ii,t+1) = 0;
    end
    ii = Qdist(t,:) < 0; 
    Qdist(t,ii) = 0;
    
    %% Weight Calculation
    [Omega, Qdist(t,:), Obs] = weight(Qdist(t,:), Qo(t), flow_err, mod_err, MinVar);
    
    % Save prior weights for GA-MCMC
    Prior_Weight = w;
    w = w .* Omega ./ sum(w .* Omega);
    
    %% ==================== EVOLUTIONARY CYCLE (EPFM) ====================
    if GA == 1
        
        %% Evaluate fitness (cost function)
        Fitness = zeros(nSample, 1);
        for i = 1:nSample
            Fitness(i,1) = 1 - w(i,1);
        end
        
        % Initialize population structures
        empty_individual.Index = [];
        empty_individual.States = [];
        empty_individual.Cost = [];
        
        pop = repmat(empty_individual, nSample, 1);
        
        for i = 1:nSample
            pop(i).Index = i;
            pop(i).States = States(:,i,t);
            pop(i).Cost = Fitness(i,1);
        end
        
        %% Sort Population by fitness
        Costs = [pop.Cost];
        [Costs, SortOrder] = sort(Costs);
        pop = pop(SortOrder);
        WorstCost = pop(end).Cost;
        
        %% Calculate Selection Probabilities
        P = (Costs / WorstCost);
        P = P / sum(P);
        
        %% Crossover Operation
        popc_new = repmat(struct('index',[],'states',[]), nSample, 1);
        
        for k = 1:nc/2
            % Select parents using roulette wheel
            i1 = RouletteWheelSelection(P);
            i2 = RouletteWheelSelection(P);
            
            p1 = pop(i1);
            p2 = pop(i2);
            j1 = pop(i1).Index;
            j2 = pop(i2).Index;
            
            % Apply crossover
            [offspring1, offspring2] = Crossover(p1.States, p2.States, gamma);
            popc_new(j1).index = j1;
            popc_new(j1).states = offspring1;
            popc_new(j2).index = j2;
            popc_new(j2).states = offspring2;
        end
        
        %% Mutation Operation
        varr = zeros(9, 1);
        for j = 1:9
            varr(j,1) = mean(States(j,:,t));
        end
        
        popm_new = repmat(struct('index',[],'states',[]), nSample, 1);
        
        for k = 1:nm
            i = randi([1 nSample]);
            p = pop(i);
            j3 = pop(i).Index;
            
            % Apply mutation
            mutated = Mutate(p.States, mu, varr);
            popm_new(j3).index = j3;
            popm_new(j3).states = mutated;
        end
        
        %% Merge populations (crossover and mutation)
        for i = 1:nSample
            if isempty(popc_new(i).index)
                popc_new(i).index = i;
                popc_new(i).states = States(:,i,t);
            end
        end
        
        for i = 1:nSample
            if ~isempty(popm_new(i).index)
                popc_new(i).states = pomp_new(i).states;
            end
        end
        
        %% Extract new ensemble
        tem_States = zeros(9, nSample);
        for i = 1:nSample
            tem_States(:,i) = popc_new(i).states;
        end
        
        %% ==================== MCMC ACCEPTANCE/REJECTION ====================
        
        % Calculate initial weights (iw1)
        Rk = flow_err * Qo(t);
        if Rk < MinVar; Rk = MinVar; end
        iw1 = ones(1, nSample);
        
        % Use kernel smoothing density
        for Var = 1:length(States(:,1,1))
            iw1 = iw1 .* ksdensity(States(Var,:,t+1), States(Var,:,t), 'weights', Prior_Weight);
        end
        iw1 = normpdf(Qdist(t,:) - Obs, 0, Rk) .* iw1;
        
        % Calculate proposal weights (iw2)
        % Set negative states to zero
        for j = 1:length(States(:,1,1))
            ii = tem_States(j,:) < 0; 
            tem_States(j,ii) = 0;
        end
        
        % Run model for new proposal states
        for j = 1:nSample
            parm = Params(:,j,t);
            [statesp1(:,j), xp1(j)] = sacrun(parm, tem_States(:,j), ...
                Pr_pert(((t-1)*4+1):((t-1)*4+4),j), Pr_pet(((t-1)*4+1):((t-1)*4+4),j), 1);
        end
        
        % Set negative values to zero
        ii = statesp1 < 0; statesp1(ii) = 0;
        ii = xp1 < 0; xp1(ii) = 0;
        
        % Add model noise
        Pred1 = xp1 + mod_err * xp1 .* randn(1, length(xp1));
        iw2 = ones(1, nSample);
        
        % Use kernel smoothing density
        for Var = 1:length(States(:,1,1))
            iw2 = iw2 .* ksdensity(tem_States(Var,:), States(Var,:,t), 'weights', Prior_Weight);
        end
        iw2 = normpdf(Pred1 - Obs, 0, Rk) .* iw2;
        
        % MCMC acceptance step
        for j = 1:nSample
            if (iw2(j) / iw1(j)) > rand(1)
                States(:,j,t) = tem_States(:,j);
                States(:,j,t+1) = statesp1(:,j);
                Qdist(t,j) = Pred1(j);
            end
        end
        
        clear statesp1 Pred1 xp1;
        
        % Set negative values to zero (final check)
        for j = 1:length(States(:,1,1))
            ii = States(j,:,t+1) < 0; 
            States(j,ii,t+1) = 0;
        end
        ii = Qdist(t,:) < 0; 
        Qdist(t,ii) = 0;
        
        % Recalculate weights
        [Omega, Qdist(t,:), Obs] = weight(Qdist(t,:), Qo(t), flow_err, mod_err, MinVar);
        w = w .* Omega ./ sum(w .* Omega);
        
    end % End GA section
    
    %% ==================== PF-MCMC PARAMETER UPDATE ====================
    PriorWeight = w;
    Neff = 1 / sum(w.^2);
    Index(t,1) = Neff;
    Weight(t,:) = w';
    
    % Calculate VVM variables
    Diff(t) = mean(Qdist(t,:)) - Qo(t);
    AbsDiff(t) = abs(Diff(t));
    
    if Diff(t) < 0
        UB(t) = quantile(Qdist(t,:), 0.75) - mean(Qdist(t,:));
    else
        UB(t) = mean(Qdist(t,:)) - quantile(Qdist(t,:), 0.25);
    end
    
    if t > 1
        Gamma(t) = Gamma(t-1);
    end
    
    %% MCMC Parameter Update
    if PFMCMC == 1 && Neff < (nSample * 0.5)
        
        % Calculate parameter standard deviation
        ThetaDev = std(Params(:,:,t), 0, 2);
        
        % Resampling
        index = resampling(w);
        States(:,:,t+1) = States(:,index,t+1);
        states_prior = States(:,index,t);
        Params(:,:,t+1) = Params(:,index,t);
        Qdist(t,:) = Qdist(t,index);
        Pr = Pr_pert(((t-1)*4+1):((t-1)*4+4), index);
        Pe = Pr_pet(((t-1)*4+1):((t-1)*4+4), index);
        Obs = Obs(index);
        
        % Calculate kernel densities for parameters
        Rk = flow_err * Qo(t);
        if Rk < MinVar; Rk = MinVar; end
        w1 = ones(1, nSample);
        
        if Kernel == 1
            % Use kernel smoothing density  
            for Var = 1:length(Params(:,1,1))
                w1 = w1 .* ksdensity(Params(Var,:,t+1), Params(Var,:,t), 'weights', PriorWeight);
            end
            w1 = normpdf(Qdist(t,:) - Obs, 0, Rk) .* w1;
        end
        
        % Get proposal parameters with VVM
        if t > Lag
            temp = mean(Gamma((t-Lag+1):t));
            ER = (median(AbsDiff((t-Lag+1):t) ./ UB((t-Lag+1):t)) - 1) * Tau + 1;
            Gamma(t) = ER * mean(Gamma((t-Lag+1):t));
        else
            temp = mean(Gamma(1:t));
            ER = (median(AbsDiff(1:t) ./ UB(1:t)) - 1) * Tau + 1;
            Gamma(t) = ER * mean(Gamma(1:t));
        end
        
        % Constrain Gamma
        if abs(Gamma(t) - temp) > 0.05
            if Gamma(t) > temp
                Gamma(t) = temp + 0.05;
            else
                Gamma(t) = temp - 0.05;
            end
        end
        
        if Gamma(t) > 0.9
            Gamma(t) = 0.9;
        elseif Gamma(t) < 0.1
            Gamma(t) = 0.1;
        end
        
        % Add noise to parameters
        Paramsp = Params(:,:,t+1) + repmat(ThetaDev, 1, nSample) .* ...
                  randn(length(Params(:,1,1)), nSample) * Gamma(t);
        
        % Constrain parameters within bounds
        for j = 1:length(Params(:,1,1))
            ii = Paramsp(j,:) < Xlower(j); 
            Paramsp(j,ii) = Xlower(j);
            ii = Paramsp(j,:) > Xupper(j); 
            Paramsp(j,ii) = Xupper(j);
        end
        
        % Run model with proposal parameters
        for j = 1:nSample
            [statesp(:,j), xp(j)] = sacrun(Paramsp(:,j), states_prior(:,j), ...
                                          Pr(:,j), Pe(:,j), 1);
        end
        
        % Set negative values to zero
        ii = statesp < 0; statesp(ii) = 0;
        ii = xp < 0; xp(ii) = 0;
        
        % Add model noise
        Pred = xp + mod_err * xp .* randn(1, length(xp));
        wp = ones(1, nSample);
        
        % Calculate proposal weights
        if Kernel == 1
            for Var = 1:length(Params(:,1,1))
                wp = wp .* ksdensity(Paramsp(Var,:), Params(Var,:,t), 'weights', PriorWeight);
            end
            wp = normpdf(Pred - Obs, 0, Rk) .* wp;
        end
        
        % MCMC acceptance
        bb = 0;
        for j = 1:nSample
            if (wp(j) / w1(j)) > rand(1)
                bb = bb + 1;
                Params(:,j,t+1) = Paramsp(:,j);
                States(:,j,t+1) = statesp(:,j);
                Qdist(t,j) = Pred(j);
            end
        end
        
        Succ(t) = bb / nSample;
        clear statesp Pred xp;
        
        % Set uniform weights
        w = ones(nSample, 1) / nSample;
        Weight(t,:) = w';
        
    else
        % No resampling needed
        Params(:,:,t+1) = Params(:,:,t);
    end
    
    % Progress indicator
    if mod(t, 50) == 0
        fprintf('Processing time step %d/%d\n', t, nda);
    end
    
end % End main time loop

%% Save results
save('Output_EPFM.mat', 'States', 'Params', 'Qdist', 'Qo', 'Weight', 'Index', 'Gamma', 'Succ');

fprintf('EPFM simulation completed successfully!\n');
fprintf('Results saved to Output_EPFM.mat\n');

end
