# <span style="color:green"> <strong> General notes on GPry</strong></span> 
## n_initial & max_initial
<strong>n_initial</strong> est le nombre de points initiaux finis (c'est-à-dire où la posterior a une valeur finie, pas -inf) que le Runner doit obtenir avant de démarrer la boucle d'acquisition active.
Defaut: 3 * dimensions => 8 params = 24 initital

Fonctionnement

Avant d'entraîner le processus gaussien (GP) pour la première fois, GPry tire des points depuis le prior (ou la référence, si elle est définie) et évalue la posterior.
Il continue jusqu'à avoir n_initial points avec une valeur finie de log-posterior.
Ces points servent de jeu d'entraînement initial pour le GP, puis la boucle d'acquisition (optimisation bayésienne avec l'acquisition function, par exemple LogExp) commence.

Paramètres associés
<strong>max_initial</strong> : nombre maximal de points tirés pour essayer d'atteindre n_initial points finis. S'il est dépassé sans y parvenir, le Runner s'arrête avec une erreur. Cela arrive quand la région de posterior non nulle est minuscule par rapport au prior.
defaut: 30 * (dimensions)**1.5  => 8 parametres => 680

## Critères de convergence:
Le dernier composant de notre algorithme est son critère de convergence, qui doit permettre d'arrêter l'algorithme dès que — ou, du moins, peu après que le processus gaussien (GP) a atteint une précision suffisante dans la modélisation du logarithme de la distribution a posteriori.

### CorrectCounter
Un critère peu coûteux appelé <strong>CorrectCounter</strong>, qui arrête l’algorithme lorsque les prédictions du GP aux nouveaux points acquis correspondent de manière répétée aux vraies valeurs du log-posterior à une tolérance près :

$$\vert{}\mu_{\text{GP+SVM}}(x) - \log p(x)\vert{} < \varepsilon_{\text{abs}} + \vert{}y_{\max} - \mu_{\text{GP+SVM}}(x)\vert{} \cdot \varepsilon_{\text{rel}},$$

où $y_{\max}$ est la valeur maximale de la log-vraisemblance a posteriori issue de l’échantillon actuel du processus gaussien (GP), et où $\mu_{\text{GP+SVM}}(x)$ correspond à la prédiction du GP au point $x$ avant que celui-ci n’ait été ajusté à ce point. Ce critère peut être calculé à un coût pratiquement nul, étant donné que $\mu_{\text{GP+SVM}}(x)$ et $\log p(x)$ ont déjà été déterminés dans le cadre de la procédure d’acquisition. Si cette condition est remplie à plusieurs reprises consécutives, nous considérons que le modèle a convergé et nous arrêtons l’algorithme. Dans ce contexte, la convergence garantit qu’en moyenne, les nouvelles évaluations du GP correspondront, au moins approximativement, à la véritable valeur.

## Runner options
n_initial : Number of finite initial truth evaluations before starting the BO loop (default: 3 * number of dimensions)

max_initial : Maximum number of truth evaluations at initialization. If it is reached before n_initial finite points have been found, the run will fail. To avoid that, try decreasing the volume of your prior (default: 30 * (number of dimensions)**1.5).

max_total : Maximum number of attempted sampling points before the run stops. This is useful if you e.g. want to restrict the maximum computation resources (default: 70 * (number of dimensions)**1.5 or max_initial, whichever is largest).

max_finite : Maximum number of sampling points accepted into the GP training set before the run stops. This might be useful if you use the DontConverge convergence criterion, specifying exactly how many points you want to have in your GP. If you set this limit by hand and find that it is easily saturated, try decreasing the volume of your prior (default: max_total).

n_points_per_acq : Number of points which are aquired with Kriging believer for every acquisition step. It will be adjusted within a 20% tolerance to match a multiple of the number of parallel processes (default: number of dimensions).

fit_full_every : Number of iterations between full GP hyperparameters fits, including several restarts of the optimiser. Pass ‘np.inf’ or a large number to never refit with restarts (default : 2 * sqrt(number of dimensions)).

fit_simple_every : Similar to fit_full_every, but with a single optimiser run from the last optimum hyperparameters. Overridden by fit_full_every where it matches its periodicity. Pass np.inf or a large number to never refit from last optimum (default : 1, i.e. every iteration).

### KL divergence
Idée générale

À chaque itération de la boucle d'acquisition, le GP est mis à jour avec de nouveaux points, donc la posterior approximée par le GP change. Quand on a convergé, ajouter des points ne doit plus changer significativement cette posterior. Le critère KL mesure cette variation entre deux itérations successives.

Comment c'est calculé

À l'itération i, on prend la posterior surrogate (la moyenne du GP convertie en log-posterior).
On en tire des échantillons (via un MCMC ou un nested sampler sur le surrogate), ou on réutilise ceux de l'itération précédente en les repondérant.
On approxime les deux posteriors (itération i et i-1) par des gaussiennes, avec leurs moyennes μ et leurs matrices de covariance Σ, ce qui permet d'avoir une KL en forme fermée :
$$D_{KL}(p_i \| p_{i-1}) = \frac{1}{2}\left[\mathrm{tr}(\Sigma_{i-1}^{-1}\Sigma_i) + (\mu_{i-1}-\mu_i)^T\Sigma_{i-1}^{-1}( \mu_{i-1}-\mu_i) - d + \ln\frac{\det\Sigma_{i-1}}{\det\Sigma_i}\right]$$
Si cette KL passe sous un seuil (limit) pendant un certain nombre d'itérations consécutives, le Runner considère que le run a convergé.

Intuition

Le terme en μ capte un déplacement du centre de la posterior.
Les termes en Σ captent un changement de largeur ou de forme.
Une KL petite signifie donc que les contours de la posterior ne bougent plus.

Limites

L'approximation gaussienne est correcte pour des posteriors unimodales et pas trop non gaussiennes. Pour des posteriors banane ou multimodales, la KL peut être trompeuse ou ne capter qu'une partie des changements.
Le critère ne regarde que la stabilité du surrogate, pas sa justesse. Un GP peut être stable mais faux s'il n'a jamais exploré un mode.
Le calcul demande un échantillonnage du surrogate à chaque itération, ce qui ajoute un coût (faible comparé à une vraie likelihood coûteuse).

Alternative

Le critère CorrectCounter (souvent celui par défaut) fonctionne différemment. Il vérifie que les valeurs prédites par le GP aux ndefault: 30 * (number of dimensions)**1.5)ouveaux points sont proches des vraies valeurs de la posterior pendant plusieurs itérations d'affilée. Il teste donc la qualité de la prédiction, pas la stabilité de la posterior. Les deux peuvent être combinés dans une liste de critères.





# <span style="color:green"> <strong> Benchmark results:</strong></span> 


# job 65619261 
# Directory 20261203_111252

# Slurm directive
- SBATCH --time=20:00:00
- SBATCH --ntasks=8
- SBATCH --cpus-per-task=1
- SBATCH --mem-per-cpu=500      # ~4 Go total for 8 mpi processes


## <span style="color:cyan"> <strong>Priors: 8 free parameters & 4 ref bounds </strong> </span>


## Sampler
[grpy]
- n_initial = 25,
- max_initial = 2500,
- max_total = 10000


## Job Wall-clock time: 05:57:54
Note:  (indicates that your Slurm job ran for 5 hours, 57 minutes, and 54 seconds in real-world time.)


## Results

### ✅ 1/ It passed the fisrt step: get n_initial finite values (~1h20) 
 - 96%|█████████▌| 24/25 [1:22:35<01:36, 96.68s/it]-

### 🔴 2/ It did not converged because the maximum number of truth evaluations (10000) has been reached before it converged.
- Total truth evals: 9992 (501 finite) of 10000    
- 6 hours for 9992 truth evals and only 501 finite
- ~501 finite evals / 9992 thruth eval. -> 1/20


### Convergence
![alt text](image.png)
![alt text](image-1.png)


## Proposed solutions:
1/ increase the number of max_total -> From 10 000 to 200 000 
2/ incerease n_points_per_acq and the number of MPI preocess to speedup the process
3/ Modify the convergence criteria pass to the Runner and so not use the default ones.



# job  65614658
# Directory  20261203_090207

# Slurm directive
- SBATCH --job-name=4_ref_bounds
- SBATCH --time=02:00:00
- SBATCH --ntasks=4
- SBATCH --partition=lsst
- SBATCH --cpus-per-task=1
- SBATCH --mem-per-cpu=500      
- SBATCH --output=slurm-%j.out
- SBATCH --error=slurm-%j.err



## <span style="color:cyan"> <strong>Priors: 4 free parameters & 4 ref bounds </strong> </span>


## Sampler
[grpy] (default values)


## Job Wall-clock time: 00:10:36

## Results

### ✅ 1/ The fisrt step passed 

### ✅ 2/ converged Yes
![alt text](image-2.png)

### Convergence

![alt text](image-3.png)
![alt text](image-4.png)



# job  65586096
# Directory 20261203_065900 

# Slurm directive
- SBATCH --job-name=8_param_2
- SBATCH --time=24:00:00
- SBATCH --ntasks=8
- SBATCH --partition=hpc,lsst
- SBATCH --cpus-per-task=1
- SBATCH --mem-per-cpu=500      # ~80 Go au total ; ajustez selon vos besoins
- SBATCH --output=slurm-%j.out
- SBATCH --error=slurm-%j.err



## <span style="color:cyan"> <strong>Priors: 8 free parameters & 0 ref bounds </strong> </span>

## Sampler
[grpy]
n_initial = 100,
max_initial = 40000,
max_total = 100000



## Job Wall-clock time: Job Wall-clock time: 1-00:00:29
🔴 It overlapp the Slurm job time max defined above

## Results

### ✅ 1/ The fisrt step passed-
- 100%|██████████| 100/100 [18:27:55<00:00, 664.75s/it]
- 87568 location(s), of which 100 returned a finite value (0,15 %)

18:27:55 hoiurs for 100 finites

### 🔴 2/ converged NO
The job was killed before concvergence because it overlapped the defined Slurm job  max time


### Convergence
No Convergence info in output file


## Proposed solutions:
- Add the ref bounds for all the free parameters
- Reduce the n umber of n_initial



# job  TEMPLATE
# Directory 

# Slurm directive



## <span style="color:cyan"> <strong>Priors: ? free parameters & ? ref bounds </strong> </span>

### [cosmological_parameters]

### [firecrown_number_counts]


## Sampler
[grpy]


## Job Wall-clock time:


## Results

### ✅ 1/ The fisrt step is passed YES/NO]-

### 🔴 2/ converged YES/NO


### Convergence


## Proposed solutions:


