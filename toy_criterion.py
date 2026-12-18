import numpy as np
import matplotlib.pyplot as plt

def setup_population(seed=1719029909, N=1000, b=1.0):
    # Setting up the population inside a function. 
    # N = 1000, b = 1.0 (the mean of Exp(1))
    
    # Generate the same random number if seed = 1719029909 not used
    # Produces the same population for any run
    if seed is not None:
        np.random.seed(1719029909)

    # Draw N random numbers from exp(1) distribution
    z = np.random.exponential(scale=1.0, size=N)
    y = z + 0.25 * z * np.random.normal(size=N)
    
    low= z <= b
    high= z > b

    return {
        'zl': z[low],   
        'yl': y[low],   ## low stratum (low variability)
        'zh': z[high],  
        'yh': y[high],  ## high stratum (high variability)
    }


# Following Ryan's syspps function from criterion.R    
def syspps(xin, n, r=None):
    # xin = Total number of units in the stratum (1,...,N_j)
    # n = expected sample size
    # r ~ U[0,1] (if an explicit value is not provided)
    
    if r is None:
        r = np.random.uniform()

    xin = np.asarray(xin, dtype=float)
    n   = np.atleast_1d(np.asarray(n, dtype=float))  # np.atleast_1d ensures n is always an array, even if a single scalar is passed
    N   = len(xin)

    U = np.random.permutation(N)   # STEP 0
    x = xin[U]                     #x <- xin[U] 
    x = x / x.sum()                #x <- x/sum(x)
    pi = np.outer(x, n)            #pi <- x %o% n (x already sums to 1, so n can be float)
    
    ## below code exactly follows the R code snippet:
    # for (i in 1:ncol(pi)) {    ## Loops over each column (each sample size)
    # while(max(pi[,i]) > 1) { ## Redistributing the probabilities (Step 3-a-ii)
    #   gt1 <- pi[,i] > 1
    #   leq1 <- pi[,i] <= 1 
    #   pigt1 <- pi[gt1, i]
    #   pileq1 <- pi[leq1, i]
    #   pi[leq1, i] <- (1 + sum(pigt1 - 1)/sum(pileq1))*pileq1
    #   pi[gt1, i] <- 1
    #   stopifnot(abs(sum(pi[,i]) - n[i]) < 1e-8) 
    # }
    for j in range(len(n)):
        while pi[:, j].max() > 1 + 1e-10:  # 10^-10tolerance for floating point errors
            gt1  = pi[:, j] > 1                     
            leq1 = ~gt1 # elements not in gt1 (<=1)
            pigt1 = pi[gt1, j]
            pileq1 = pi[leq1, j]
            pi[leq1, j] = (1 + np.sum(pigt1 - 1) / np.sum(pileq1)) * pileq1
            pi[gt1, j]  = 1.0
            # instead of stopping when: abs(sum(pi[,i]) - n[i]) < 1e-8, raise value error
            if abs(pi[:, j].sum() - n[j]) >= 1e-8:
                raise ValueError(f"Sum of pi for column {j} is not close to n[{j}] after redistribution")
            
    # for j in range(len(n)):
    #     # Trying Lyndon's suggestion in place of Step 3(a)(ii) 
    #     while pi[:, j].max() > 1 + 1e-10: # 10^-10 tolerance for floating point errors
    #         gt1  = pi[:, j] > 1
    #         leq1 = ~gt1 # elements not in gt1 (<=1)
    #         excess = (pi[gt1, j] - 1).sum() #total excess probability
    #         pi[leq1, j] = (1 + excess / pi[leq1, j].sum()) * pi[leq1, j] #excess equally redistributed to leq1 elements
    #         pi[gt1, j]  = 1.0

    pi = np.clip(pi, 0.0, 1.0)   # if any floating point errors make sure pi in [0,1] (instead of stopifnot(all(pi <= 1)))
    
    b    = np.cumsum(pi, axis=0)     # column sum
    blag = np.vstack([np.zeros(len(n)), b[:-1]])    # blag <- rbind(0, head(b, -1)), set b0 = 0
    s = np.floor(blag - r) != np.floor(b - r)   # s <- floor(blag - r) != floor(b - r)
    s_out  = np.empty_like(s)  # empty array for unscrambled s
    pi_out = np.empty_like(pi) # empty array for unscrambled pi
    s_out[U]  = s    # put units in s and pi back in original order
    pi_out[U] = pi

    return {'s': s_out, 'pi': pi_out} #s gives a T/F matrix of selected units, pi has the corresponding inclusion probabilities

## criterion and matrix criterion function--> Monte Carlo variance estimation for given nh value
def matrix_criterion(nh, pop, M, B, C, mvar=False):
    # Number of Monte Carlo replicates (M) = 1000
    # pop = setup_population(seed=SEED)
    # Budget = 200, Cost ratio = 2
    # If mvar = False (default), only compute the variance of the sample means (variance estimate for given nh)
    # If mvar = True, also compute the MC variance of the variance estimates (uncertainty of variance estimate) --> From Ryan's code

    zl, yl = pop['zl'], pop['yl']
    zh, yh = pop['zh'], pop['yh']
    
    nh = np.atleast_1d(np.asarray(nh, dtype=float))  # makes sure nh is an array + nh is float (not necessarily integer)
    nl = np.minimum(B - C * nh, len(yl)).astype(float) #same for nl, and nl can't exceed low stratum size (len(yl))
    
    sample_means = np.full((M, len(nh)), np.nan) #sample_means <- matrix(data = NA_real_, nrow = maxM, ncol = length(nh))
    # Rows are MC iterations, and columns are nh values

    # Compute sample means using M no. of Monte Carlo estimates
    for i in range(M):
        # skipped the printing p part
        
        spiil = syspps(zl, nl) # Draw a syspps sample for each nl
        weights_l = spiil['s'].astype(float) / spiil['pi']   # selected units get weight 1/pi, others 0 (False/pi = 0, True/pi = 1/pi)
        syls = np.sum(weights_l * yl[:, np.newaxis], axis=0)  # column-wise sum of weight*yl
        denom_l = np.sum(weights_l, axis=0) #col-wise sum of low stratum weights (gives HT estimate of low N size)                  

        # same for nh 
        spiiu = syspps(zh, nh)
        weights_h = spiiu['s'].astype(float) / spiiu['pi']
        syus = np.sum(weights_h * yh[:, np.newaxis], axis=0)
        denom_h = np.sum(weights_h, axis=0)  #HT estimate of high N size

        sample_means[i, :] = (syls + syus) / (denom_l + denom_h) #sample_means[i,] <- (syls + syus)/(colsums(spiil$s/spiil$pi) + colsums(spiiu$s/spiiu$pi))

    
    variances = np.var(sample_means, axis=0, ddof=1).reshape(1, -1) # ddof=1 divides by M-1 giving unbiased sample variance
    result = {'noisy_criterion': variances} #store the variances in a matrix (1 row, length(nh) columns) as in R code

    # Finding the MC variance of the variance estimates (uncertainty of variance estimate)
    # if M increases, variance estimate better
    # ret<- list(noisy_criterion = variances) loop in R code
    if mvar:
        # Uncertainty of variance estimate (MC variance of variance estimates across M runs)
        mu      = sample_means.mean(axis=0)    #mean of sample means within each nh, across MC runs
        var_M   = variances[0]                 #similarly, variance of sample means 
        mc_noise = (
            np.mean(((sample_means - mu)**2 - var_M)**2, axis=0) / np.sqrt(M)
        )
        result['noise_var'] = mc_noise.reshape(1, -1) #If mvar=True, reshape mc variance to (1, length(nh)) same matrix shape as 'noisy_criterion': variances
    return result

# B = 200            # budget
# C = 2              # cost ratio
def criterion(nh, pop, M, B, C):
    # criterion() function of R code, returns variance estimate for a single nh value 
    result = matrix_criterion(np.array([float(nh)]), pop, M=M, B=B, C=C)
    return float(result['noisy_criterion'][0, 0]) # variance estimate stored in noisy_criterion matrix


SEED = 1719029909   # same as Ryan's code (but won't be the same as in R because differences in random number generation) 
pop = setup_population(seed=SEED)

print(f"Population generated.")
print(f"  Low  stratum size (N_low) = {len(pop['zl'])}")
print(f"  High stratum size (N_high) = {len(pop['zh'])}")
print()