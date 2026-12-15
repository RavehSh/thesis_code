# Projects Summary

## General

This document's goal is to briefly summarize the projects I've been working on as part of my thesis in order to organize and brainstorm what might be missing in order to complete the thesis.

There are 3 main projects:

1. E. Coli size-regulation (main project)

2. Flagellar gene expression & Simpson's Paradox

3. Correlation between growth rate and Ribosomal precentage (commonly referred to as $\phi_R$ / pR).

## E. Coli size-regulation

### Background

In previous papers (such as Kar&al. , PNAS, 2023) - it was found that E.Coli exhibit roughly an "adder" strategy from birth to division - meaning, they approximately aim to add a constant volume from their birth to division. This can be seen both by using linear regression of D (division) vs. B (Birth), or more commonly - by observing Corr(B,D)$\approx0.5$ . Equivilantly (and more naturally for the model I'm about to discuss), since $B_{i+1}\approx0.5D_i$, we get $Cor(B_i,B_{i+1})\approx0.5$.

In new data that we've received from our collaborator that includes Constriction size data as well ("./data/Jaan_9Exp.xlsx"), I've found that there seems to be an Adder from Constriction to Constriction ($Cor(C_i,C_{i+1})\approx0.5$).

My work on this data is divided to the following parts:

1. Naive analytical model (autoregresice linear markov chain)

2. A more elaborate model that includes DNA division initiation (known to play a role in size regulation)

3. Data Analysis - Bayesian analysis & Bootstrapping
   
   1. Sidetrack - improvement/insights on existing Bayesian framework

## 1. Naive AR(1) model

To explain the C-C adder, I started by assuming a simple model of $B_i \rarr C_i \rarr D_i \rarr B_{i+1} \rarr \dots$  Where the arrow relations $X \rarr Y$ are of the form $Y=a_{xy}X+b_y+Noise_y$ .

I've found that for this kind of model, for every $X\in(B,C,D)$, we get $Corr(X_i,X_{i+1})=a_{BC}a_{CD}a_{DB}\equiv a_{cycle}$ . Thus basically claiming that under this model, if we observe Birth-Division adder (or equivalently Birth-Birth adder, assuming noise from Division to Birth is negligable), then observing constriction-constriction adder comes "from free", since all cycle-correlations are equal to ~0.5.

## 2. Introducing DNA inititation to the model & Wright's path analysis

On the next part I introduced DNA initation to the model, making it no longer AR(1). You can see the exact model at "unused/cell_cycle_simulation/simple_simulation.py", function "run_simulation". For calculating the C-C Correlation here, I first treated a simpler model ("X-Y model"), which you can see in the lyx file "./XY model and wright analysis  copy.lyx". I've found that wright's path analysis is useful for this kind of size-regulation models, and calculated the C-C correlation under this model. An interesting result of this model is that D-D correlation is expected to be lower than C-C correlation, which is partially observed from the data.

The main discrepancy in the data, which I've yet to find an explanation for, is that the B-B correlation seems to be almost consistently higher then D-D correlation, which has no good explanation in any of the models I came up with. 



## 3. Bayesian analysis

To find "error bars" and extract parameters more accurately from the data, I used two methods:

1. Bootstrapping for X-X correlations (not a lot to elaborate on, you can find the work under Notebooks/bootstrapping.ipynb)

2. Bigger - applying the bayesian MCMC method  developed by Sheinman&Biswas from my group on the data (see notebooks/bayesian_analysis.ipynb).

These two methods provided me with errorbars (and boxplox) for the cycle correlations/coefficients; However, they haven't solved the core problem of B-B correlation being bigger than that of D-D/C-C.

### 3.1 Improvement on the existing Bayesian method

Before applying the bayesian method, I played with it on synthetic data and tested the relations between parameters. I've discovered that there's essentially a redundancy/degeneracy between intrinsic noise and measurement noise, and that better results can be obtained if the measurement noise is set to be 0 (it is later essentially "absorved" into the calculated intrinsic noise, and the received results are smoother and seem to converge faster.)

## 2. Flagellar gene expression & Simpson's paradox

Following a draft by Garcia-Alcala, Kratz & Cluzel, which found a "Simpson's paradox" between Flagellar gene activity ($A_U$) and growth rate ($\kappa $): negative correlation on population level, positive correlation on single-cell level (within populations). Why they provided a possible explanation in the paper, I've found a much simpler model reproducing the results (each strain has a constant allocation to flagellar proteins, $f_U$) - and retrieved the Simpson's paradox (See "simulate_and_plot_simpsons_paradox in simulations/ProteomeSim/prot_single_cell_sim.py).



To my PI's request, I tested if there are models in which the Simpson's paradox is not retrieved, just to see that the result is not completely trivial due to the identity $A_U =f_U\cdot\kappa$ - and indeed found quiet a few (that's what we've been working on over the last few sessions - 15-19.8.26).

## 3. $\kappa/\phi_R$ correlation and CV Hypothesis.

I tried to explore the Simpson's paradox of the relation between growth rate and ribosomal precentage - Big correlation on the population level, not so much so on the single cell level (within population).

Under the prevalent model, $\kappa=(\phi_R-\phi_R^{min})\cdot k_t$ where $k_t$ is the (nutrition dependent) translational efficiency - and so I hypothesized a relation between the aformentioned correlation and the CV ratio of $k_t$ and $\phi_R$ : corr(kappa,pR)=1/sqrt(1+CV_kt^2/CV_pR^2).

I then tested (with your help) quite a few different ideas for noise-schemes and models to see whent this relation holds and when it does not - see ProteomeSim/check_CV_hypothesis.py . Briefly - the result is that the relation breaks once I introduce a feedback from $\phi_R$ to $k_t$.

### 3.1 A surprising "phase change" in the model

As a sidenote, a cute little finding is that in many models I've receivd instead a sigmodial behaviour going from 1 to -1 quickly at around $CV Ratio =1$. After a discussion we've uncovered that this is due to the fact that the simulation took place around the optimal steady-state (optimal in terms of $\kappa(\phi_R)$) - so when the ribosomes are slightly smaller due to noise we get a poistive slope -> positive correlation~1, and when they get slightly bigger than the optimal value, we have a negative slope -> positive correlation ~1.

It's perhaps important to note that I do not now of any data that supports this kind of finding - the correlations found in nature are usually close to 0 in the single-cell value, so this seems to be mainly a little fun,interesting result in the context of the model - not sure if it's anything worth writing about.
