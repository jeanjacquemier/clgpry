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
n_initial : Nombre d'évaluations « finies » (valeurs numériques valides) initiales avant de démarrer la boucle d'optimisation bayésienne (par défaut : 3 * nombre de dimensions).

max_initial : Nombre maximal d'évaluations lors de la phase d'initialisation. Si ce seuil est atteint avant que n_initial points valides n'aient été obtenus, l'exécution échouera. Pour éviter cela, essayez de réduire le volume de votre distribution a priori (par défaut : 30 * (nombre de dimensions)**1,5).

max_total : Nombre maximal de points d'échantillonnage tentés avant l'arrêt de l'exécution. Ceci est utile, par exemple, si vous souhaitez limiter les ressources de calcul (par défaut : 70 * (nombre de dimensions)**1,5 ou max_initial, selon la valeur la plus élevée).

max_finite : Nombre maximal de points d'échantillonnage acceptés dans l'ensemble d'entraînement du processus gaussien (GP) avant l'arrêt de l'exécution. Cela peut être utile si vous utilisez le critère de convergence « DontConverge », en spécifiant précisément le nombre de points souhaités dans votre GP. Si vous définissez cette limite manuellement et constatez qu'elle est rapidement atteinte, essayez de réduire le volume de votre distribution a priori (par défaut : max_total).

n_points_per_acq : Nombre de points acquis via la stratégie « Kriging believer » à chaque étape d'acquisition. Cette valeur est ajustée, avec une tolérance de 20 %, pour correspondre à un multiple du nombre de processus parallèles (par défaut : nombre de dimensions).

fit_full_every : Nombre d'itérations entre chaque ajustement complet des hyperparamètres du GP, incluant plusieurs redémarrages de l'optimiseur. Utilisez « np.inf » ou un nombre très élevé pour désactiver ces réajustements complets (par défaut : 2 * sqrt(nombre de dimensions)).

fit_simple_every : Similaire à « fit_full_every », mais avec une exécution unique de l'optimiseur, en partant des hyperparamètres optimaux précédents. Cette valeur est ignorée lorsque sa périodicité coïncide avec celle de « fit_full_every ». Utilisez « np.inf » ou un nombre très élevé pour désactiver ces réajustements à partir de l'optimum précédent (par défaut : 1, soit à chaque itération).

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

# [Benchmarks result](./tab_result.md) 