# AI-Based Cancer Screening and Treatment Coverage Analysis Using AIS and PSO

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-green)
![AIS](https://img.shields.io/badge/Optimization-AIS-purple)
![PSO](https://img.shields.io/badge/Optimization-PSO-red)
![Healthcare](https://img.shields.io/badge/Domain-Healthcare%20Analytics-brightgreen)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-yellow)

---

## 1. Project Overview

The **AI-Based Cancer Screening and Treatment Coverage Analysis Using AIS and PSO** project is a healthcare analytics and computational intelligence framework designed to analyze reported cancer control programme services and investigate simulated healthcare resource allocation strategies.

The project integrates Artificial Neural Networks (ANN), Artificial Immune System (AIS), Particle Swarm Optimization (PSO), statistical analysis, and machine learning algorithms to study resource allocation under different hypothetical demand, priority, capacity, and budget conditions.

The framework compares conventional machine learning algorithms with bio-inspired optimization techniques to investigate improvements in regression performance.

The primary objective is to develop a reproducible experimental framework for cancer programme service analysis and simulated healthcare resource allocation.

> **Research Disclaimer:** This project uses four original aggregate observations and synthetically generated resource allocation scenarios. It is not a clinically validated cancer diagnosis, treatment recommendation, or patient risk prediction system.

---

## 2. Project Visualization

### Baseline Model Performance

![Model Accuracy Graph](accuracy_graph.png)

The above visualization represents the regression performance of the evaluated machine learning models using the coefficient of determination (R²).

The graph provides a comparative representation of the baseline ANN and other regression algorithms.

Since this project addresses a regression problem, R² is used instead of conventional classification accuracy.

---

## 3. Problem Statement

Cancer control programmes require effective planning, resource distribution, screening infrastructure, and service monitoring.

Historical aggregate datasets provide useful information about reported service volumes but may lack detailed patient-level observations, population denominators, geographical information, and operational constraints.

This project investigates the following computational problems:

- Analysis of reported cancer programme service counts.
- Identification of differences between service categories.
- Simulation of alternative healthcare resource allocation scenarios.
- Development of ANN-based allocation models.
- Optimization of ANN hyperparameters using AIS.
- Optimization of ANN hyperparameters using PSO.
- Comparative evaluation of conventional and optimized models.
- Visualization of model performance and optimization convergence.

The proposed system demonstrates how computational intelligence techniques can approximate a predefined resource allocation policy.

---

## 4. Project Objectives

The major objectives of this project are:

1. Analyze historical cancer programme service data.
2. Perform data cleaning and preprocessing.
3. Calculate statistical characteristics of reported services.
4. Analyze category-wise service distribution.
5. Generate synthetic healthcare allocation scenarios.
6. Develop an Artificial Neural Network regression model.
7. Implement Artificial Immune System optimization.
8. Implement Particle Swarm Optimization.
9. Optimize neural network hyperparameters.
10. Compare conventional and optimized machine learning models.
11. Evaluate models using standard regression metrics.
12. Generate graphical representations of experimental results.
13. Export model predictions and evaluation results.
14. Save trained models in reusable formats.
15. Establish a reproducible healthcare analytics research framework.

---

## 5. Dataset Information

### Dataset Name

Patients Treated for Cancer Under Cancer Control Programme

### Dataset File

```text
patients_treated_for_cancer_under_cancer_control_programme_2007-08_2009.csv
```

### Dataset Attributes

| Attribute | Description |
|-----------|-------------|
| Sl.No | Serial number |
| Description | Cancer programme service category |
| Numbers | Reported service count |

### Original Dataset

| Serial Number | Service Category | Reported Count |
|---------------|------------------|---------------:|
| 1 | Cervical Screening | 39,202 |
| 2 | PAP Smear | 37,292 |
| 3 | Breast Cancer | 4,656 |
| 4 | Oral Cavity | 6,088 |
| | **Total** | **87,238** |

### Service Distribution

| Service Category | Percentage of Summed Counts |
|------------------|----------------------------:|
| Cervical Screening | 44.94% |
| PAP Smear | 42.75% |
| Breast Cancer | 5.34% |
| Oral Cavity | 6.98% |

Percentages are rounded independently.

### Dataset Characteristics

- Original records: 4
- Original attributes: 3
- Service categories: 4
- Total reported counts: 87,238
- Data type: Aggregate healthcare programme data
- Application domain: Healthcare analytics
- Machine learning task: Simulated allocation regression

### Dataset Limitations

The dataset does not contain:

- Individual patient records.
- Patient demographic information.
- Cancer diagnosis labels.
- Treatment outcomes.
- Population denominators.
- Detailed geographical information.
- Separate annual observations.
- Actual healthcare expenditure.
- Hospital capacity measurements.

Reported categories may overlap. Therefore, the total count should not be interpreted as the number of unique patients.

The percentage distribution represents shares of reported counts, not population-level screening coverage rates.

---

## 6. Technologies Used

| Technology | Application |
|------------|-------------|
| Python | Core programming language |
| NumPy | Numerical computation |
| Pandas | Data preprocessing and analysis |
| TensorFlow | Deep learning |
| Keras | ANN development |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model artifact serialization |
| PyYAML | Configuration management |
| JSON | Architecture and metadata storage |
| HDF5 | Trained neural network storage |
| Jupyter Notebook | Experimental development |

---

## 7. System Architecture

```mermaid
graph TD
    A[Original Cancer Programme Dataset] --> B[Data Preprocessing]
    B --> C[Statistical Analysis]
    C --> D[Feature Engineering]
    D --> E[Synthetic Scenario Generation]
    E --> F[Training Validation Testing Split]
    F --> G[Feature Scaling]
    G --> H[Baseline ANN]
    G --> I[Conventional ML Models]
    G --> J[AIS Optimization]
    G --> K[PSO Optimization]
    J --> L[AIS Optimized ANN]
    K --> M[PSO Optimized ANN]
    H --> N[Performance Evaluation]
    I --> N
    L --> N
    M --> N
    N --> O[Model Comparison]
    O --> P[Graph Generation]
    O --> Q[Prediction CSV Files]
    O --> R[Evaluation CSV Files]
    O --> S[Model Serialization]
```

---

## 8. Project Methodology

### 8.1 Data Collection

The original CSV dataset contains reported counts associated with four cancer control programme service categories.

The dataset is loaded using the Pandas library.

### 8.2 Data Preprocessing

The preprocessing stage includes:

- Removing unnecessary whitespace.
- Validating required columns.
- Converting service counts into numerical values.
- Handling missing values.
- Removing invalid numerical observations.
- Resetting dataset indices.
- Assigning numerical category identifiers.
- Calculating relative service distributions.

### 8.3 Statistical Analysis

The statistical analysis module calculates:

- Total reported service counts.
- Mean service count.
- Median service count.
- Standard deviation.
- Maximum service count.
- Minimum service count.
- Category-wise percentage distribution.
- Relative service gaps.
- Service rankings.

### 8.4 Feature Engineering

The following derived features are generated:

| Feature | Description |
|---------|-------------|
| Service_Percentage | Percentage of summed reported counts |
| Service_Rank | Rank based on reported service volume |
| Normalized_Count | Count relative to the maximum count |
| Relative_Service_Gap | Difference from maximum reported count |
| Category_ID | Numerical service category identifier |

The simulated ANN input features are:

| Feature | Description |
|---------|-------------|
| Category_ID | Service category identifier |
| Historical_Count | Original reported count |
| Historical_Share | Relative historical count |
| Demand_Multiplier | Simulated demand variation |
| Priority_Weight | Simulated allocation priority |
| Capacity_Factor | Simulated capacity condition |
| Total_Budget | Hypothetical resource budget |
| Scenario_Total_Score | Combined allocation score |

The target variable is:

```text
Target_Allocation
```

---

## 9. Mathematical Formulation

### 9.1 Service Percentage

The percentage contribution of each service category is calculated as:

$$
P_i = \frac{N_i}{\sum_{j=1}^{n}N_j}\times100
$$

Where:

- $P_i$ represents the percentage contribution.
- $N_i$ represents the reported count of category i.
- $n$ represents the number of service categories.

### 9.2 Normalized Service Count

$$
N_i^{norm} = \frac{N_i}{N_{max}}
$$

Where:

- $N_i$ represents the original service count.
- $N_{max}$ represents the maximum reported count.

### 9.3 Relative Service Gap

$$
G_i = N_{max} - N_i
$$

The relative service gap measures the numerical difference between a service category and the category with the highest reported count.

It does not represent clinically established unmet healthcare demand.

### 9.4 Simulated Demand

$$
D_i = N_i \times M_i
$$

Where:

- $D_i$ represents simulated demand.
- $N_i$ represents the historical count.
- $M_i$ represents a hypothetical demand multiplier.

### 9.5 Resource Allocation Score

$$
S_i = \frac{D_i \times W_i}{C_i}
$$

Where:

- $S_i$ represents the allocation score.
- $D_i$ represents simulated demand.
- $W_i$ represents the simulated priority weight.
- $C_i$ represents the simulated capacity factor.

### 9.6 Target Resource Allocation

$$
A_i = B \times \frac{S_i}{\sum_{j=1}^{n}S_j}
$$

Where:

- $A_i$ represents the target allocation.
- $B$ represents the total hypothetical budget.
- $S_i$ represents the allocation score.

The target allocations satisfy:

$$
\sum_{i=1}^{n} A_i = B
$$

This formula defines the synthetic target policy used for training and evaluation.

---

## 10. Synthetic Scenario Generation

The original dataset contains only four aggregate observations, which are insufficient for meaningful supervised learning on real-world clinical outcomes.

Therefore, synthetic scenarios are generated to demonstrate the computational framework.

### Simulation Configuration

| Parameter | Minimum | Maximum |
|-----------|--------:|--------:|
| Demand Multiplier | 0.80 | 1.30 |
| Priority Weight | 0.80 | 1.50 |
| Capacity Factor | 0.70 | 1.00 |
| Hypothetical Budget | 1,000 | 10,000 |

### Generated Dataset

| Parameter | Value |
|-----------|------:|
| Original observations | 4 |
| Synthetic scenarios | 2,500 |
| Categories per scenario | 4 |
| Total synthetic records | 10,000 |
| Input features | 8 |
| Target variables | 1 |
| Random seed | 42 |

### Dataset Splitting

| Dataset | Percentage | Records |
|---------|-----------:|--------:|
| Training | 64% | 6,400 |
| Validation | 16% | 1,600 |
| Testing | 20% | 2,000 |

Complete scenarios are separated during dataset splitting to prevent records belonging to the same scenario from appearing in different subsets.

The synthetic records represent hypothetical allocation conditions and are not additional real patient observations.

---

## 11. Machine Learning Algorithms

The project implements and compares the following algorithms:

| Algorithm | Category |
|-----------|----------|
| Linear Regression | Statistical learning |
| Decision Tree Regressor | Tree-based learning |
| Random Forest Regressor | Ensemble learning |
| Artificial Neural Network | Deep learning |
| AIS Optimized ANN | Bio-inspired optimization |
| PSO Optimized ANN | Swarm intelligence |
| Mathematical Reference | Deterministic allocation policy |

### 11.1 Linear Regression

Linear Regression establishes a linear relationship between input features and the target allocation.

$$
\hat{y} = \beta_0 + \sum_{i=1}^{n}\beta_i x_i
$$

It serves as a conventional regression baseline.

### 11.2 Decision Tree Regressor

Decision Tree Regression recursively divides the feature space into smaller regions and estimates target values based on learned decision rules.

### 11.3 Random Forest Regressor

Random Forest combines multiple decision trees to produce ensemble predictions.

$$
\hat{y} = \frac{1}{T}\sum_{i=1}^{T}f_i(x)
$$

Where T represents the number of decision trees.

The Random Forest model also provides feature importance estimates.

### 11.4 Artificial Neural Network

The ANN learns nonlinear relationships between the simulated allocation features and target resource allocations.

---

## 12. Baseline ANN Architecture

```mermaid
graph TD
    A[Input Layer - 8 Features] --> B[Dense Layer - 128 Neurons]
    B --> C[Dropout - 0.10]
    C --> D[Dense Layer - 64 Neurons]
    D --> E[Dense Layer - 32 Neurons]
    E --> F[Dense Layer - 16 Neurons]
    F --> G[Output Layer - 1 Neuron]
    G --> H[Predicted Resource Allocation]
```

### ANN Configuration

| Parameter | Value |
|-----------|-------|
| Input features | 8 |
| Hidden layer 1 | 128 neurons |
| Hidden layer 2 | 64 neurons |
| Hidden layer 3 | 32 neurons |
| Hidden layer 4 | 16 neurons |
| Activation function | ReLU |
| Output activation | Linear |
| Dropout rate | 0.10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Mean Squared Error |
| Maximum epochs | 150 |
| Batch size | 32 |
| Early stopping | Enabled |

### ReLU Activation Function

$$
f(x) = \max(0,x)
$$

### Neural Network Output

$$
\hat{y} = f(Wx+b)
$$

Where:

- W represents trainable weights.
- x represents input features.
- b represents bias.
- f represents the activation function.

---

## 13. Artificial Immune System Optimization

Artificial Immune System (AIS) is a bio-inspired computational intelligence technique inspired by the adaptive immune system.

This project implements the Clonal Selection Algorithm (CLONALG) to optimize ANN hyperparameters.

### AIS Optimization Process

1. Initialize a population of antibodies.
2. Decode antibodies into ANN hyperparameters.
3. Train candidate neural networks.
4. Calculate validation RMSE.
5. Determine antibody affinity.
6. Select high-affinity antibodies.
7. Generate antibody clones.
8. Apply affinity-dependent hypermutation.
9. Evaluate mutated antibodies.
10. Preserve the best-performing antibodies.
11. Introduce random antibodies to maintain diversity.
12. Select the best hyperparameter configuration.
13. Train the final optimized ANN.

### AIS Architecture

```mermaid
graph TD
    A[Initialize Antibody Population] --> B[Decode Hyperparameters]
    B --> C[Train Candidate ANN]
    C --> D[Calculate Validation RMSE]
    D --> E[Calculate Antibody Affinity]
    E --> F[Select Best Antibodies]
    F --> G[Cloning]
    G --> H[Hypermutation]
    H --> I[Evaluate New Antibodies]
    I --> J[Population Selection]
    J --> K[Diversity Maintenance]
    K --> L{Maximum Generations Reached}
    L -->|No| B
    L -->|Yes| M[Best Antibody]
    M --> N[AIS Optimized ANN]
```

### Antibody Representation

Each antibody contains five normalized genes:

$$
Ab = [h_1,h_2,h_3,\eta,d]
$$

Where:

- $h_1$ represents first hidden layer neurons.
- $h_2$ represents second hidden layer neurons.
- $h_3$ represents third hidden layer neurons.
- $\eta$ represents the learning rate.
- $d$ represents the dropout rate.

### Affinity Function

$$
Affinity = \frac{1}{1+RMSE}
$$

Higher affinity indicates lower validation prediction error.

### AIS Configuration

| Parameter | Value |
|-----------|------:|
| Antibody population | 8 |
| Generations | 10 |
| Selected antibodies | 3 |
| Maximum clones per antibody | 3 |
| Initial mutation rate | 0.20 |
| Antibody dimensions | 5 |
| Candidate training epochs | 20 |
| Final training epochs | 150 |
| Final batch size | 64 |

### AIS Objective Function

$$
\min RMSE_{validation}
$$

The test dataset is excluded from AIS hyperparameter selection.

---

## 14. Particle Swarm Optimization

Particle Swarm Optimization (PSO) is a population-based optimization algorithm inspired by the collective behavior of bird flocks and fish schools.

In this project, PSO searches for ANN hyperparameters that minimize validation RMSE.

### PSO Optimization Process

1. Initialize particle positions.
2. Initialize particle velocities.
3. Decode particle positions into ANN hyperparameters.
4. Train candidate neural networks.
5. Evaluate validation fitness.
6. Update personal best positions.
7. Update the global best position.
8. Calculate new particle velocities.
9. Update particle positions.
10. Apply search-space constraints.
11. Repeat until the stopping condition is satisfied.
12. Train the final PSO-optimized ANN.

### PSO Architecture

```mermaid
graph TD
    A[Initialize Particle Swarm] --> B[Initialize Velocities]
    B --> C[Decode Particle Positions]
    C --> D[Train Candidate ANN]
    D --> E[Calculate Validation RMSE]
    E --> F[Update Personal Best]
    F --> G[Update Global Best]
    G --> H[Update Particle Velocity]
    H --> I[Update Particle Position]
    I --> J{Maximum Iterations Reached}
    J -->|No| C
    J -->|Yes| K[Best Particle]
    K --> L[PSO Optimized ANN]
```

### Particle Representation

$$
X_i = [h_1,h_2,h_3,\eta,d]
$$

### Velocity Update Equation

$$
v_i^{t+1} =
wv_i^t +
c_1r_1(p_i-x_i^t) +
c_2r_2(g-x_i^t)
$$

Where:

- $v_i^t$ represents the current particle velocity.
- $w$ represents the inertia weight.
- $c_1$ represents the cognitive coefficient.
- $c_2$ represents the social coefficient.
- $r_1$ and $r_2$ represent random values.
- $p_i$ represents the personal best position.
- $g$ represents the global best position.

### Position Update Equation

$$
x_i^{t+1}=x_i^t+v_i^{t+1}
$$

### Dynamic Inertia Weight

$$
w_t=w_{max}-
(w_{max}-w_{min})
\frac{t}{T-1}
$$

Where T represents the total number of iterations.

### PSO Configuration

| Parameter | Value |
|-----------|------:|
| Number of particles | 8 |
| Number of iterations | 10 |
| Particle dimensions | 5 |
| Maximum inertia weight | 0.90 |
| Minimum inertia weight | 0.40 |
| Cognitive coefficient | 1.50 |
| Social coefficient | 1.50 |
| Maximum velocity | 0.20 |
| Candidate training epochs | 20 |
| Final training epochs | 150 |
| Final batch size | 64 |

### PSO Objective Function

$$
\min RMSE_{validation}
$$

The test dataset is reserved for final evaluation.

---

## 15. Hyperparameter Search Space

Both AIS and PSO optimize the following ANN parameters:

| Hyperparameter | Minimum | Maximum |
|----------------|--------:|--------:|
| First hidden layer neurons | 32 | 256 |
| Second hidden layer neurons | 16 | 128 |
| Third hidden layer neurons | 8 | 64 |
| Learning rate | 0.0001 | 0.01 |
| Dropout rate | 0.00 | 0.30 |

The fourth hidden layer contains 16 neurons.

Candidate configurations are evaluated using validation RMSE.

The best-performing configuration is used to train the final optimized neural network.

---

## 16. AIS vs PSO Comparison

| Feature | AIS | PSO |
|---------|-----|-----|
| Biological inspiration | Immune system | Swarm behavior |
| Search agent | Antibody | Particle |
| Search mechanism | Cloning and mutation | Velocity and position |
| Memory mechanism | Best antibodies | Personal and global best |
| Exploration | Hypermutation | Stochastic movement |
| Exploitation | Affinity selection | Cognitive and social learning |
| Diversity control | Random antibody replacement | Particle movement |
| Objective function | Validation RMSE | Validation RMSE |
| Optimized model | ANN | ANN |
| Output prefix | ais_ | pso_ |

The project evaluates AIS and PSO independently.

Neither algorithm is assumed to outperform the other before experimental evaluation.

---

## 17. Budget-Constrained Prediction

ANN predictions are postprocessed to maintain nonnegative allocations and preserve the total hypothetical budget.

First, negative predictions are clipped:

$$
\hat{A}_i^{+}=\max(0,\hat{A}_i)
$$

The predictions are then normalized:

$$
\hat{A}_i^{final} =
B \times
\frac{\hat{A}_i^{+}}
{\sum_{j=1}^{n}\hat{A}_j^{+}}
$$

If all predictions are zero, the budget is distributed equally across the service categories.

This ensures:

$$
\hat{A}_i^{final}\geq0
$$

and:

$$
\sum_{i=1}^{n}\hat{A}_i^{final}=B
$$

These constraints apply to simulated resource allocations rather than actual healthcare budgets.

---

## 18. Performance Evaluation Metrics

### 18.1 Coefficient of Determination (R²)

$$
R^2 =
1-
\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

A higher R² generally indicates better regression performance on the same evaluation dataset.

### 18.2 Mean Absolute Error (MAE)

$$
MAE =
\frac{1}{n}
\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

Lower MAE indicates smaller average absolute prediction error.

### 18.3 Mean Squared Error (MSE)

$$
MSE =
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

### 18.4 Root Mean Squared Error (RMSE)

$$
RMSE =
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
$$

RMSE penalizes larger prediction errors and serves as the optimization objective.

### 18.5 Mean Absolute Percentage Error (MAPE)

$$
MAPE =
\frac{100}{n}
\sum_{i=1}^{n}
\left|
\frac{y_i-\hat{y}_i}{y_i}
\right|
$$

The implementation uses a small numerical safeguard to avoid division by zero.

### 18.6 Optimization Improvement

$$
Improvement(\%) =
\frac{
RMSE_{baseline}-RMSE_{optimized}
}{
RMSE_{baseline}
}
\times100
$$

A positive value indicates error reduction.

A negative value indicates that the optimized model performed worse than the baseline.

---

## 19. Experimental Results

The framework generates model evaluation results automatically during execution.

| Model | R² | MAE | MSE | RMSE | MAPE |
|-------|----|-----|-----|------|------|
| Linear Regression | Computed | Computed | Computed | Computed | Computed |
| Decision Tree | Computed | Computed | Computed | Computed | Computed |
| Random Forest | Computed | Computed | Computed | Computed | Computed |
| Baseline ANN | Computed | Computed | Computed | Computed | Computed |
| AIS Optimized ANN | Computed | Computed | Computed | Computed | Computed |
| PSO Optimized ANN | Computed | Computed | Computed | Computed | Computed |
| Mathematical Reference | Computed | Computed | Computed | Computed | Computed |

The numerical results are stored in:

```text
results.csv
ais_results.csv
pso_results.csv
```

No fixed or fabricated accuracy values are used.

The mathematical reference is expected to achieve near-perfect performance because it defines the synthetic target policy itself.

The experimental results measure approximation of that policy rather than real-world clinical prediction performance.

---

## 20. Visualization Modules

The project generates multiple visualization files to support experimental analysis.

| Visualization | Description |
|---------------|-------------|
| accuracy_graph.png | Regression R² comparison |
| heatmap.png | Feature correlation analysis |
| comparison_graph.png | Comparative error analysis |
| results_graph.png | Model RMSE comparison |
| predictions_graph.png | Target vs predicted allocation |
| distribution_graph.png | Original service distribution |
| percentage_distribution_graph.png | Percentage distribution |
| loss_graph.png | Training and validation loss |
| training_performance_graph.png | Training and validation MAE |
| residual_graph.png | Residual error analysis |
| regression_graph.png | Target vs prediction scatter plot |
| category_prediction_graph.png | Category-wise allocation analysis |
| error_distribution_graph.png | Prediction error distribution |
| feature_importance_graph.png | Random Forest feature importance |

### AIS Visualizations

| Visualization | Description |
|---------------|-------------|
| ais_accuracy_graph.png | AIS regression performance |
| ais_heatmap.png | Feature correlation |
| ais_comparison_graph.png | AIS model comparison |
| ais_results_graph.png | AIS evaluation metrics |
| ais_predictions_graph.png | AIS allocation predictions |
| ais_convergence_graph.png | Optimization convergence |
| ais_affinity_graph.png | Antibody affinity evolution |
| ais_improvement_graph.png | Improvement over baseline |

### PSO Visualizations

| Visualization | Description |
|---------------|-------------|
| pso_accuracy_graph.png | PSO regression performance |
| pso_heatmap.png | Feature correlation |
| pso_comparison_graph.png | PSO model comparison |
| pso_results_graph.png | PSO evaluation metrics |
| pso_predictions_graph.png | PSO allocation predictions |
| pso_convergence_graph.png | Global best convergence |
| pso_fitness_graph.png | Fitness evolution |
| pso_swarm_diversity_graph.png | Swarm diversity |
| pso_inertia_weight_graph.png | Dynamic inertia weight |
| pso_particle_fitness_heatmap.png | Particle-wise fitness |
| pso_improvement_graph.png | Improvement over baseline |
| pso_optimization_comparison_graph.png | Optimization model comparison |
| pso_ais_pso_convergence_comparison.png | AIS vs PSO convergence, when available |

---

## 21. Project Directory Structure

```text
AI-Based Cancer Screening and Treatment Coverage Analysis/
│
├── README.md
│
├── patients_treated_for_cancer_under_cancer_control_programme_2007-08_2009.csv
│
├── model.h5
├── model.pkl
├── model.yaml
├── model.json
├── comparison_models.pkl
├── evaluation_summary.json
│
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── results_graph.png
├── predictions_graph.png
├── distribution_graph.png
├── percentage_distribution_graph.png
├── loss_graph.png
├── training_performance_graph.png
├── residual_graph.png
├── regression_graph.png
├── category_prediction_graph.png
├── error_distribution_graph.png
├── feature_importance_graph.png
│
├── results.csv
├── predictions.csv
├── service_analysis.csv
├── category_results.csv
├── feature_importance.csv
│
├── ais_model.h5
├── ais_model.pkl
├── ais_model.yaml
├── ais_model.json
├── ais_comparison_models.pkl
├── ais_best_parameters.json
├── ais_evaluation_summary.json
│
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_results_graph.png
├── ais_predictions_graph.png
├── ais_convergence_graph.png
├── ais_affinity_graph.png
├── ais_loss_graph.png
├── ais_training_performance_graph.png
├── ais_distribution_graph.png
├── ais_percentage_distribution_graph.png
├── ais_residual_graph.png
├── ais_regression_graph.png
├── ais_error_distribution_graph.png
├── ais_category_prediction_graph.png
├── ais_feature_importance_graph.png
├── ais_improvement_graph.png
│
├── ais_results.csv
├── ais_predictions.csv
├── ais_service_analysis.csv
├── ais_synthetic_dataset.csv
├── ais_optimization_history.csv
├── ais_fitness_evaluations.csv
├── ais_category_results.csv
├── ais_feature_importance.csv
├── ais_improvement_results.csv
├── ais_training_history.csv
│
├── pso_model.h5
├── pso_model.pkl
├── pso_model.yaml
├── pso_model.json
├── pso_comparison_models.pkl
├── pso_best_parameters.json
├── pso_evaluation_summary.json
│
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_results_graph.png
├── pso_predictions_graph.png
├── pso_convergence_graph.png
├── pso_fitness_graph.png
├── pso_swarm_diversity_graph.png
├── pso_inertia_weight_graph.png
├── pso_particle_fitness_heatmap.png
├── pso_loss_graph.png
├── pso_training_performance_graph.png
├── pso_distribution_graph.png
├── pso_percentage_distribution_graph.png
├── pso_residual_graph.png
├── pso_regression_graph.png
├── pso_error_distribution_graph.png
├── pso_category_prediction_graph.png
├── pso_feature_importance_graph.png
├── pso_improvement_graph.png
├── pso_optimization_comparison_graph.png
├── pso_ais_pso_convergence_comparison.png
│
├── pso_results.csv
├── pso_predictions.csv
├── pso_service_analysis.csv
├── pso_synthetic_dataset.csv
├── pso_optimization_history.csv
├── pso_particle_history.csv
├── pso_fitness_evaluations.csv
├── pso_category_results.csv
├── pso_feature_importance.csv
├── pso_improvement_results.csv
├── pso_optimization_comparison.csv
└── pso_training_history.csv
```

The directory structure represents expected outputs after successful execution of all project modules.

The AIS vs PSO convergence comparison requires compatible AIS model and optimization history files.

---

## 22. Model Serialization

The trained models are exported in multiple formats to support reproducibility and future integration.

| Format | Purpose |
|--------|---------|
| H5 | Complete trained Keras model |
| PKL | Preprocessing objects, metrics and model metadata |
| YAML | Model and optimization configuration |
| JSON | Neural network architecture |
| CSV | Predictions, evaluation and optimization history |
| PNG | Graphical visualization |

### Baseline Model Files

```text
model.h5
model.pkl
model.yaml
model.json
```

### AIS Model Files

```text
ais_model.h5
ais_model.pkl
ais_model.yaml
ais_model.json
```

### PSO Model Files

```text
pso_model.h5
pso_model.pkl
pso_model.yaml
pso_model.json
```

The JSON architecture files do not independently contain trained neural network weights.

The H5 files contain the trained neural networks.

---

## 23. Installation and Setup

### Prerequisites

- Python environment compatible with TensorFlow
- Jupyter Notebook or JupyterLab
- Anaconda or Miniconda (optional)
- Git (optional)
- Minimum 8 GB RAM recommended
- CPU or compatible GPU

### Step 1: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 2: Activate the Environment

For Windows:

```bash
venv\Scripts\activate
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn
pip install scikit-learn tensorflow
pip install joblib pyyaml h5py
pip install jupyter notebook
```

Alternatively, install the dependencies inside Jupyter Notebook:

```python
%pip install numpy pandas matplotlib seaborn scikit-learn tensorflow joblib pyyaml h5py
```

### Step 4: Start Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Configure the Dataset Path

```python
BASE_DIR = r"C:\Users\sagni\Downloads\AI-Based Cancer Screening and Treatment Coverage Analysis"
```

For portable execution from the project directory:

```python
from pathlib import Path

BASE_DIR = Path.cwd()

DATA_PATH = BASE_DIR / (
    "patients_treated_for_cancer_under_cancer_control_programme_2007-08_2009.csv"
)
```

---

## 24. Requirements

The following dependencies can be placed inside a `requirements.txt` file:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow
joblib
PyYAML
h5py
jupyter
notebook
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

For strict experimental reproducibility, record the exact installed package versions after successful execution.

```bash
pip freeze > requirements-lock.txt
```

---

## 25. Execution Workflow

The recommended execution sequence is:

### Stage 1: Baseline Model Generation

Execute the baseline ANN training code to generate:

```text
model.h5
model.pkl
model.yaml
model.json
```

### Stage 2: Baseline Evaluation

Execute the baseline visualization and evaluation code to generate:

```text
accuracy_graph.png
heatmap.png
comparison_graph.png
results.csv
results_graph.png
predictions.csv
predictions_graph.png
```

### Stage 3: AIS Optimization

Execute the AIS single-cell implementation.

All generated output files use:

```text
ais_
```

### Stage 4: PSO Optimization

Execute the PSO single-cell implementation.

All generated output files use:

```text
pso_
```

### Stage 5: Comparative Evaluation

Analyze:

```text
results.csv
ais_results.csv
pso_results.csv
```

The PSO implementation can also load compatible baseline and AIS models to generate a combined optimization comparison.

---

## 26. Loading a Trained Model

The saved models can be loaded for simulated allocation inference.

```python
import joblib
import tensorflow as tf

model = tf.keras.models.load_model(
    "pso_model.h5",
    compile=False
)

artifacts = joblib.load("pso_model.pkl")

feature_scaler = artifacts["feature_scaler"]
target_scaler = artifacts["target_scaler"]

features = artifacts["feature_columns"]

print("Model loaded successfully.")

print("Required features:", features)
```

Only load PKL files from trusted sources.

---

## 27. Example Resource Allocation Prediction

The following example generates a hypothetical allocation scenario using the saved PSO model.

```python
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

model = tf.keras.models.load_model(
    "pso_model.h5",
    compile=False
)

artifacts = joblib.load("pso_model.pkl")

feature_scaler = artifacts["feature_scaler"]
target_scaler = artifacts["target_scaler"]

features = artifacts["feature_columns"]

historical_counts = np.asarray(
    artifacts["historical_counts"],
    dtype=float
)

historical_shares = np.asarray(
    artifacts["historical_shares"],
    dtype=float
)

category_mapping = artifacts["category_mapping"]

n = len(historical_counts)

budget = 5000.0

demand_multiplier = np.full(n, 1.10)

priority_weights = np.full(n, 1.20)

capacity_factors = np.full(n, 0.90)

scores = (
    historical_counts
    * demand_multiplier
    * priority_weights
    / capacity_factors
)

input_df = pd.DataFrame({
    "Category_ID": np.arange(n),
    "Historical_Count": historical_counts,
    "Historical_Share": historical_shares,
    "Demand_Multiplier": demand_multiplier,
    "Priority_Weight": priority_weights,
    "Capacity_Factor": capacity_factors,
    "Total_Budget": budget,
    "Scenario_Total_Score": scores.sum()
})

X = feature_scaler.transform(
    input_df[features]
)

scaled_predictions = model.predict(
    X,
    verbose=0
)

predictions = target_scaler.inverse_transform(
    scaled_predictions
).flatten()

predictions = np.maximum(
    predictions,
    0
)

if predictions.sum() > 0:

    predictions = (
        predictions
        / predictions.sum()
    ) * budget

else:

    predictions = np.full(
        n,
        budget / n
    )

result = pd.DataFrame({
    "Category": [
        category_mapping[i]
        for i in range(n)
    ],
    "Predicted_Allocation": predictions
})

print(result)

print(
    "Total Predicted Allocation:",
    result["Predicted_Allocation"].sum()
)
```

The example uses a hypothetical budget of 5,000 resource units.

It does not represent a recommended real-world healthcare budget.

---

## 28. Output CSV Files

### Results CSV

The evaluation CSV files contain:

| Column | Description |
|--------|-------------|
| Model | Evaluated algorithm |
| R2_Score | Coefficient of determination |
| MAE | Mean absolute error |
| MSE | Mean squared error |
| RMSE | Root mean squared error |
| MAPE_Percentage | Mean absolute percentage error |
| Evaluation_Data | Evaluation dataset description |

### Predictions CSV

The prediction CSV files contain:

- Scenario identifier.
- Service category.
- Historical count.
- Simulated demand multiplier.
- Simulated priority weight.
- Simulated capacity factor.
- Total hypothetical budget.
- Target allocation.
- Predicted allocation.
- Absolute prediction error.
- Percentage prediction error.
- Prediction residual.

### Optimization History CSV

The AIS and PSO optimization histories contain:

- Generation or iteration number.
- Best validation RMSE.
- Mean population RMSE.
- Worst population RMSE.
- Optimized hidden layer sizes.
- Learning rate.
- Dropout rate.
- Fitness or affinity information.

PSO additionally records inertia weight, particle fitness, velocity magnitude and swarm diversity.

---

## 29. Research Contributions

The major computational contributions of this project include:

- Integration of healthcare service analysis with machine learning.
- Development of a synthetic scenario generation framework.
- Implementation of budget-constrained allocation predictions.
- ANN hyperparameter optimization using AIS.
- ANN hyperparameter optimization using PSO.
- Comparative analysis of conventional and optimized models.
- Scenario-level training and testing separation.
- Validation-based optimization.
- Automated performance visualization.
- Reusable model serialization.
- Reproducible experimental configuration.

The project provides an experimental integration of existing computational intelligence techniques.

Claims of scientific novelty or superiority require further literature review and empirical validation.

---

## 30. Potential Applications

The proposed research framework can support exploratory studies involving:

- Healthcare programme analytics.
- Cancer screening service monitoring.
- Hypothetical resource allocation.
- Healthcare planning simulations.
- Public health data visualization.
- Computational intelligence research.
- ANN hyperparameter optimization.
- Bio-inspired optimization benchmarking.
- Academic machine learning projects.
- Healthcare decision-support research prototypes.

Real-world deployment would require additional validated data, domain expertise, operational constraints, and appropriate governance.

---

## 31. Advantages

- Automated data preprocessing.
- Multiple machine learning algorithms.
- Integration of AIS and PSO optimization.
- Nonlinear regression modeling.
- Budget-constrained prediction postprocessing.
- Scenario-based dataset splitting.
- Multiple evaluation metrics.
- Automated graph generation.
- Category-wise analysis.
- Model export in multiple formats.
- Independent optimization output files.
- Reproducible experimental settings.
- Extensible project architecture.

---

## 32. Limitations

Despite the computational capabilities of the proposed framework, the following limitations must be considered:

1. The original dataset contains only four aggregate observations.
2. The synthetic dataset does not provide independent clinical evidence.
3. Reported service counts may include overlapping categories.
4. Population-level screening coverage cannot be calculated.
5. Patient-level cancer risk cannot be estimated.
6. Real healthcare demand cannot be inferred reliably.
7. Actual treatment effectiveness cannot be evaluated.
8. Simulated capacity and priority values are hypothetical.
9. AIS and PSO may require substantial computational resources.
10. Optimized models are not guaranteed to outperform the baseline.
11. AIS and PSO may use different computational search budgets.
12. A single random seed is insufficient for strong statistical conclusions.
13. The mathematical allocation policy is directly computable without an ANN.
14. The model has not undergone clinical validation.
15. The framework should not be used for autonomous medical decisions.

---

## 33. Future Enhancements

Future development may include:

- Integration of larger healthcare datasets.
- Patient-level data analysis with appropriate privacy safeguards.
- District-wise and state-wise service analysis.
- Population-based screening coverage estimation.
- Historical time-series analysis.
- Geospatial healthcare service mapping.
- Hospital infrastructure analysis.
- Healthcare expenditure modeling.
- Multi-objective resource allocation optimization.
- Hybrid AIS-PSO optimization.
- Genetic Algorithm optimization.
- Ant Colony Optimization.
- Differential Evolution optimization.
- Bayesian hyperparameter optimization.
- Explainable AI using SHAP.
- Statistical significance testing.
- Multiple-seed experimental evaluation.
- Equal-budget optimizer benchmarking.
- Uncertainty quantification.
- Streamlit-based interactive dashboards.
- REST API integration.
- Docker-based deployment.
- Independent validation using real healthcare data.

---

## 34. Reproducibility

The project uses a fixed random seed:

```python
SEED = 42
```

The baseline, AIS, and PSO implementations use the same synthetic scenario generation policy and scenario-level dataset splitting procedure.

For a rigorous experimental comparison, future studies should also control:

- Number of candidate model evaluations.
- Candidate training epochs.
- Final training budgets.
- Batch sizes.
- Hardware configuration.
- TensorFlow version.
- Random initialization.
- Number of independent experimental runs.

Identical random seeds do not guarantee identical numerical results across all hardware and software environments.

---

## 35. Ethical Considerations

This project is intended for educational and research purposes.

The framework does not provide:

- Medical diagnosis.
- Cancer treatment recommendations.
- Patient-level risk assessments.
- Clinical screening recommendations.
- Validated healthcare funding decisions.

Any real-world healthcare application must involve qualified healthcare professionals, appropriate ethical review, data protection measures, and independent clinical validation.

Synthetic data and simulated performance must be clearly identified in research publications and presentations.

---

## 36. Conclusion

The **AI-Based Cancer Screening and Treatment Coverage Analysis Using AIS and PSO** project presents an experimental computational intelligence framework for analyzing reported cancer programme services and approximating simulated resource allocation policies.

The project combines statistical analysis, conventional machine learning, Artificial Neural Networks, Artificial Immune System optimization, and Particle Swarm Optimization.

The implementation generates reusable trained models, evaluation metrics, optimization histories, prediction datasets, and graphical visualizations.

AIS and PSO provide alternative approaches to ANN hyperparameter optimization, allowing their experimental behavior to be compared under a common simulation framework.

The results demonstrate computational policy approximation rather than clinical prediction capability.

With larger validated datasets and more realistic operational constraints, the framework may serve as a foundation for further healthcare analytics and resource allocation research.

---

## 37. References

1. Kennedy, J., and Eberhart, R. (1995).
   Particle Swarm Optimization.
   Proceedings of the IEEE International Conference on Neural Networks.

2. De Castro, L. N., and Von Zuben, F. J. (2002).
   Learning and Optimization Using the Clonal Selection Principle.
   IEEE Transactions on Evolutionary Computation.

3. Breiman, L. (2001).
   Random Forests.
   Machine Learning, 45, 5–32.

4. Kingma, D. P., and Ba, J. (2015).
   Adam: A Method for Stochastic Optimization.
   International Conference on Learning Representations.

5. Goodfellow, I., Bengio, Y., and Courville, A. (2016).
   Deep Learning.
   MIT Press.

6. TensorFlow Documentation.
   https://www.tensorflow.org/

7. Scikit-learn Documentation.
   https://scikit-learn.org/

8. Pandas Documentation.
   https://pandas.pydata.org/

9. NumPy Documentation.
   https://numpy.org/

10. Matplotlib Documentation.
    https://matplotlib.org/

11. Seaborn Documentation.
    https://seaborn.pydata.org/

---

## 38. Author

### Sagnik Patra

**Assistant Professor**

Department of Computer Science and Engineering

KIET, Ghaziabad, Delhi-NCR, Uttar Pradesh, India

### Research Interests

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Artificial Immune Systems
- Particle Swarm Optimization
- Computational Intelligence
- Healthcare Analytics
- Bio-Inspired Optimization
- Data Science

---

## 39. License

A software license has not yet been specified for this repository.

The repository owner should select an appropriate license before permitting redistribution or modification.

The original dataset remains subject to its applicable source terms and conditions.

---

## 40. Acknowledgements

The project acknowledges the contributions of researchers and open-source communities working in:

- Artificial Intelligence
- Machine Learning
- Healthcare Analytics
- Artificial Immune Systems
- Swarm Intelligence
- Scientific Computing
- Deep Learning

Special acknowledgement is given to the developers and maintainers of Python, TensorFlow, Keras, Scikit-learn, Pandas, NumPy, Matplotlib, and Seaborn.

---

## 41. Support

If you find this project useful:

- Star the repository.
- Report issues.
- Suggest improvements.
- Contribute additional experimental approaches.
- Explore extensions using validated healthcare datasets.

---

## Keywords

Artificial Intelligence, Cancer Screening, Cancer Control Programme,
Healthcare Analytics, Resource Allocation, Machine Learning,
Deep Learning, Artificial Neural Network, Artificial Immune System,
AIS, CLONALG, Particle Swarm Optimization, PSO, Regression,
Bio-Inspired Optimization, Hyperparameter Optimization,
Random Forest, Decision Tree, Predictive Analytics,
Synthetic Data, Computational Intelligence, TensorFlow, Python.

---

**AI-Based Cancer Screening and Treatment Coverage Analysis Using AIS and PSO**

**Developed for Academic Research and Computational Intelligence Experimentation**

**Healthcare Analytics | Artificial Intelligence | Bio-Inspired Optimization**
