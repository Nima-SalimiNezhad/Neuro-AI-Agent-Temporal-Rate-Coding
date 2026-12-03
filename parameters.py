## parametrs
'''......................... imports ................................'''

from brian2 import *
import numpy as np

'''......................... main ................................'''
main_dir = r'D:\Python\01_simulation_Robotic\Navigation_sim'
result_dir = r'{}\Results'.format(main_dir)

'''......................... constant parameters ................................'''

rand_seed = 2   
N_neurons = 8*8    
var_sqrt = int(np.sqrt(N_neurons))

'''......................... tunable parameters ................................'''
trial_number = 3     

##################################################################################
exp_select = 0  ##  0: open        1: dynamic       2: different starting location

#################### 01 open maze #######################

ind_openmaze = 2    
SG_loc_openmaze = np.array([[27,29],    ## expA1    ==>    [27,29]
                            [40,37],    ## expA2    ==>    [40,37]
                            [54,34],    ## expA3    ==>    [54,34]  
                            ])

#################### 02 obstacles #######################

ind_dynamic = 3   

SG_loc_obstacles = np.array([[27,29],   ## 1: expB1    ==>    [27,29] 
                             [40,37],   ## 2: expB2    ==>    [40,37] 
                             [54,34],   ## 3: expB3    ==>    [54,34] 
                             [54,34],   ## 4: expB    ==>    around the starting location 
                             [54,34],   ## 5: expB    ==>    around the goal location 
                             ])

#################### 03 start location #######################

ind_startlocation =  1
SG_loc_startlocation = np.array([[34,37],   ## 0 
                                 ])

start_location_new1 = np.array([10])   
start_location_new2 = np.array([58])   
start_location_new3 = np.array([24]) 
start_location_new4 = np.array([24])   

####################################################

run_replay   = 80*ms   
# run_replay   = 10*ms  

#################################################

run_agent    = 200*ms   
run_RC       = 150*ms   
run_barrier  = 300*ms   
run_rest     = 50*ms    

I_agent   = 150     
I_Mem     = 100     
I_RC      = 100     
I_barrier = 400     

I_replay  = 230      
####################################################

RC_k1 = 3          
RC_k2 = -0.00001   

####################################################

w_PC_Mem = 45   
w_Mem_RC = 50   
w_BC_RC = 60    

wmax_PC    = 25       
Apre_PC    = 2.5      
Apost_PC   = -0.5        
taupre_PC  = 50*ms    
taupost_PC = 25*ms    

wmax_Mem = 55         
Apre_Mem  = 3.2       
Apost_Mem = -0.4      
taupre_Mem  = 50*ms   
taupost_Mem = 30*ms   

###########################################################

var_NW = 0
####
var_N = np.linspace(1, var_sqrt-2, var_sqrt-2)
var_N = var_N.astype(int)
####
var_NE = var_sqrt-1
####
var_W = np.zeros(var_sqrt-2)
for n in range(var_sqrt-2):
    var_W[n] = (n+1)*var_sqrt
var_W = var_W.astype(int)
####
var_C = np.zeros((var_sqrt-2)**2)
for n in range(var_sqrt-2):
    for m in range(var_sqrt-2):
        var_C[(n*(var_sqrt-2))+m] = ((n+1)*var_sqrt + (m+1))
var_C = var_C.astype(int)
####
var_E = np.zeros(var_sqrt-2)
for n in range(var_sqrt-2):
    var_E[n] = ((n+2)*var_sqrt - 1)
var_E = var_E.astype(int)
####
var_SW = N_neurons-var_sqrt
####
var_S = np.linspace(N_neurons-var_sqrt+1, N_neurons-2, var_sqrt-2)
var_S = var_S.astype(int)
####
var_SE = N_neurons-1

######################################################

dir_NW = np.array([0,3])
dir_SW = np.array([0,1])
dir_NE = np.array([2,3])
dir_SE = np.array([1,2])
dir_N  = np.array([0,2,3])
dir_S  = np.array([0,1,2])
dir_W  = np.array([0,1,3])
dir_E  = np.array([1,2,3])
dir_C  = np.array([0,1,2,3])