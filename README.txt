# EPFM-DataAssimilation-Hydrology
# EPFM: Evolutionary Particle Filter with Markov Chain Monte Carlo

# Development and Origin
This framework was developed at the Center for Complex Hydrosystems Research at the University of Alabama as part of the following foundational study:
Abbaszadeh, P., Moradkhani, H., & Yan, H. (2018). Enhancing hydrologic data assimilation by evolutionary particle filter and Markov chain Monte Carlo. Advances in Water Resources, 111, 192-204.
https://doi.org/10.1016/j.advwatres.2017.11.011

# Key Features
- Reduces particle degeneracy through genetic algorithm operations
- Enhanced parameter and state estimation
- Suitable for nonlinear and non-Gaussian systems
- Demonstrated improvements over standard PF-MCMC

# Research Applications
The EPFM framework has been successfully applied in various hydrological studies:
# HEAVEN Data Assimilation Framework
Abbaszadeh, P., Moradkhani, H., & Daescu, D. N. (2019). The quest for model uncertainty quantification: A hybrid ensemble and variational data assimilation framework. Water resources research, 55(3), 2407-2431.
https://doi.org/10.1029/2018WR023629
# Drought Monitoring
Gavahi, K., Abbaszadeh, P., Moradkhani, H., Zhan, X., & Hain, C. (2020). Multivariate assimilation of remotely sensed soil moisture and evapotranspiration for drought monitoring. Journal of Hydrometeorology, 21(10), 2293-2308.
https://doi.org/10.1175/JHM-D-20-0057.1
# Hurricane-Induced Flow Forecasting
Abbaszadeh, P., Gavahi, K., & Moradkhani, H. (2024). Towards a robust hydrologic data assimilation system for hurricane-induced river flow forecasting. Hydrology and Earth System Sciences Discussions, 2024, 1-40.
https://doi.org/10.5194/hess-29-2407-2025
# Multivariate Snow-Hydrologic Data Assimilation
Aderyani, F. R., Gavahi, K., & Moradkhani, H. (2025). Enhancing Hydrological Prediction in Snow-Dominant Basins Through Multivariate Calibration-Data Assimilation Framework. 

# Structure of repository
EPFM/
├── README.md
├── LICENSE
├── src/
│   ├── main/
│   │   └── EPFM_main.m
│   ├── core/
│   │   ├── weight.m
│   │   ├── resampling.m
│   │   └── LHS.m
│   ├── genetic_algorithm/
│   │   ├── Crossover.m
│   │   ├── Mutate.m
│   │   └── RouletteWheelSelection.m
│   └── utils/
       └── Synthetic.m