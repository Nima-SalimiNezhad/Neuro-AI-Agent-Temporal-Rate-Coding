'''..................................................................'''
''' 
Coding: Nima Salmi-Nezhad

paper: "Flexible Navigation of a SNN-Based Neuro-AI Agent with Integration of Temporal and Rate Coding"
authors: Nima Salimi-Nezhad, Mahmood Amiri, Herbert Peremans
2026
''' 
'''......................... imports ................................'''
from brian2 import *                
import numpy as np                  

import time
timestr = time.strftime("%Y%m%d-%H%M%S")

import warnings
warnings.filterwarnings("ignore")

from timeit import default_timer as timer

import parameters as pmt
import navigation  
'''......................... setting ................................'''
start = timer()

start_scope()

np.random.seed(pmt.rand_seed)


"....................................................... setting ..........................................................."
run_time = 0*ms  

exp_select = pmt.exp_select
##########################################################################
############################ network parameters ##########################
##########################################################################

if exp_select == 0:
    ind     = pmt.ind_openmaze
    SG_loc  = pmt.SG_loc_openmaze

elif exp_select == 1:
    ind    = pmt.ind_dynamic
    SG_loc = pmt.SG_loc_obstacles

elif exp_select == 2:
    ind    = pmt.ind_startlocation  
    SG_loc = pmt.SG_loc_startlocation

N_neurons  = pmt.N_neurons

trial_number   = pmt.trial_number + 1  
I_agent        = pmt.I_agent  
I_replay       = pmt.I_replay 
I_Mem          = pmt.I_Mem    
I_RC           = pmt.I_RC     
I_barrier      = pmt.I_barrier

run_agent = pmt.run_agent
run_replay   = pmt.run_replay
run_RC       = pmt.run_RC
run_rest     = pmt.run_rest
run_barrier  = pmt.run_barrier

var_sqrt = pmt.var_sqrt
start_location = SG_loc[ind-1,0]   
goal_location  = SG_loc[ind-1,1]  


start_location_new1 = pmt.start_location_new1
start_location_new2 = pmt.start_location_new2
start_location_new3 = pmt.start_location_new3
start_location_new4 = pmt.start_location_new4
#############################################################################
############################ Synpatic parameters ############################
#############################################################################
RC_k1       = pmt.RC_k1
RC_k2       = pmt.RC_k2

w_PC_Mem     = pmt.w_PC_Mem
w_BC_RC      = pmt.w_BC_RC


wmax_PC     = pmt.wmax_PC
Apre_PC     = pmt.Apre_PC
Apost_PC    = pmt.Apost_PC
taupre_PC   = pmt.taupre_PC
taupost_PC  = pmt.taupost_PC

wmax_Mem     = pmt.wmax_Mem
Apre_Mem     = pmt.Apre_Mem
Apost_Mem    = pmt.Apost_Mem
taupre_Mem   = pmt.taupre_Mem
taupost_Mem  = pmt.taupost_Mem

#############################################################################
############################ navigation parameters ############################
#############################################################################
var_N  = pmt.var_N
var_W  = pmt.var_W
var_E  = pmt.var_E
var_S  = pmt.var_S
var_C  = pmt.var_C
var_NW = pmt.var_NW
var_NE = pmt.var_NE
var_SW = pmt.var_SW
var_SE = pmt.var_SE
###########################################################
'''......................... network ................................'''

# Network parameters
N_side = var_sqrt 
N = N_side**2 
neuron_spacing = 50  

# Create the grid positions in x and y
grid_x, grid_y = np.meshgrid(np.arange(N_side) * neuron_spacing, np.arange(N_side) * neuron_spacing)

# Flatten the grid arrays
x_positions = grid_x.flatten()
y_positions = grid_y.flatten()

# neurons
Neuron_eqs =  """ dv/dt = (0.04*v**2 + 5*v + 140 - u + I )/ms : 1
                  du/dt = (a*(b*v - u))/ms  : 1
                  I : 1
                  a : 1
                  b : 1
                  c : 1
                  d : 1
              """

Neuron_eqs_DD = """ dv/dt = (0.04*v**2 + 5*v + 140 - u + I )/ms : 1
                    du/dt = (a*(b*v - u))/ms  : 1
                    I : 1
                    a : 1
                    b : 1
                    c : 1
                    d : 1
                    x : 1  # x-position of neuron
                    y : 1  # y-position of neuron
                """

Place_Cell       = NeuronGroup(N_neurons, Neuron_eqs , threshold="v>=30", reset="v=c; u+=d", method="euler")
Memory           = NeuronGroup(N_neurons, Neuron_eqs , threshold="v>=30", reset="v=c; u+=d", method="euler")
Reward_Cell      = NeuronGroup(N_neurons, Neuron_eqs_DD , threshold="v>=30", reset="v=c; u+=d", method="euler")
Boundary_Cell    = NeuronGroup(N_neurons, Neuron_eqs , threshold="v>=30", reset="v=c; u+=d", method="euler")

Place_Cell.a = 0.1
Place_Cell.b = 0.2
Place_Cell.c = -65
Place_Cell.d = 2

Memory.a = 0.1
Memory.b = 0.2
Memory.c = -65
Memory.d = 2

Reward_Cell.a = 0.1
Reward_Cell.b = 0.2
Reward_Cell.c = -65
Reward_Cell.d = 2

Reward_Cell.x = x_positions
Reward_Cell.y = y_positions

Boundary_Cell.a = 0.1
Boundary_Cell.b = 0.2
Boundary_Cell.c = -65
Boundary_Cell.d = 2
##############################################################################################
##############################################################################################
# synapses
Syn_PC_PC   = Synapses(Place_Cell, Place_Cell,
                        '''
                        w       : 1
                        wmax    : 1
                        Apre    : 1
                        Apost   : 1
                        taupre  : second
                        taupost : second
                        k       : 1

                        dapre/dt = -apre/taupre : 1 (event-driven)
                        dapost/dt = -apost/taupost : 1 (event-driven)
                        ''',
                        on_pre='''
                        v_post += w
                        apre += Apre
                        w = clip(w+(apost*k), 0, wmax)
                        ''',
                        on_post='''
                        apost += Apost
                        w = clip(w+(apre*k), 0, wmax)
                        ''', method='linear')

Syn_PC_Mem  = Synapses(Place_Cell, Memory, 'w : 1', on_pre='v_post += w ', method='linear')

Syn_Mem_Mem = Synapses(Memory, Memory,
                        '''
                        w       : 1
                        wmax    : 1
                        Apre    : 1
                        Apost   : 1
                        taupre  : second
                        taupost : second
                        k       : 1

                        dapre/dt = -apre/taupre : 1 (event-driven)
                        dapost/dt = -apost/taupost : 1 (event-driven)
                        ''',
                        on_pre='''
                        v_post += w
                        apre += Apre
                        w = clip(w+(apost*k), 0, wmax)
                        ''',
                        on_post='''
                        apost += Apost
                        w = clip(w+(apre*k), 0, wmax)
                        ''', method='linear')


Syn_RC_RC  = Synapses(Reward_Cell, Reward_Cell, 'w : 1',  on_pre='v_post += w ', method='linear')
Syn_Mem_RC = Synapses(Memory, Reward_Cell, 'w : 1', on_pre='v_post += w ', method='linear')

Syn_PC_BC = Synapses(Place_Cell, Boundary_Cell,  'w : 1', on_pre='v_post += w ', method='linear')
Syn_BC_RC = Synapses(Boundary_Cell, Reward_Cell, 'w : 1', on_pre='v_post -= w ', method='linear')

##############################################################################################
##############################################################################################

###########################################################################
Syn_PC_PC.connect(i=var_N , j=var_N-1)
Syn_PC_PC.connect(i=var_N , j=var_N+1)
Syn_PC_PC.connect(i=var_N , j=(var_N+var_sqrt))

Syn_PC_PC.connect(i=var_W , j=var_W+1)
Syn_PC_PC.connect(i=var_W , j=var_W-var_sqrt)
Syn_PC_PC.connect(i=var_W , j=var_W+var_sqrt)

Syn_PC_PC.connect(i=var_E , j=var_E-1)
Syn_PC_PC.connect(i=var_E , j=var_E-var_sqrt)
Syn_PC_PC.connect(i=var_E , j=var_E+var_sqrt)

Syn_PC_PC.connect(i=var_S , j=var_S-1)
Syn_PC_PC.connect(i=var_S , j=var_S+1)
Syn_PC_PC.connect(i=var_S , j=(var_S-var_sqrt))

Syn_PC_PC.connect(i=var_C , j=var_C-1)
Syn_PC_PC.connect(i=var_C , j=var_C+1)
Syn_PC_PC.connect(i=var_C , j=var_C-var_sqrt)
Syn_PC_PC.connect(i=var_C , j=var_C+var_sqrt)

Syn_PC_PC.connect(i=var_NW, j=[var_NW+1,(var_NW+var_sqrt)])
Syn_PC_PC.connect(i=var_NE, j=[var_NE-1,(var_NE+var_sqrt)])
Syn_PC_PC.connect(i=var_SW, j=[var_SW+1,(var_SW-var_sqrt)])
Syn_PC_PC.connect(i=var_SE, j=[var_SE-1,(var_SE-var_sqrt)])

###############################################################################################
Syn_Mem_Mem.connect(i=var_N , j=var_N-1)
Syn_Mem_Mem.connect(i=var_N , j=var_N+1)
Syn_Mem_Mem.connect(i=var_N , j=(var_N+var_sqrt))

Syn_Mem_Mem.connect(i=var_W , j=var_W+1)
Syn_Mem_Mem.connect(i=var_W , j=var_W-var_sqrt)
Syn_Mem_Mem.connect(i=var_W , j=var_W+var_sqrt)

Syn_Mem_Mem.connect(i=var_E , j=var_E-1)
Syn_Mem_Mem.connect(i=var_E , j=var_E-var_sqrt)
Syn_Mem_Mem.connect(i=var_E , j=var_E+var_sqrt)

Syn_Mem_Mem.connect(i=var_S , j=var_S-1)
Syn_Mem_Mem.connect(i=var_S , j=var_S+1)
Syn_Mem_Mem.connect(i=var_S , j=(var_S-var_sqrt))

Syn_Mem_Mem.connect(i=var_C , j=var_C-1)
Syn_Mem_Mem.connect(i=var_C , j=var_C+1)
Syn_Mem_Mem.connect(i=var_C , j=var_C-var_sqrt)
Syn_Mem_Mem.connect(i=var_C , j=var_C+var_sqrt)

Syn_Mem_Mem.connect(i=var_NW, j=[var_NW+1,(var_NW+var_sqrt)])
Syn_Mem_Mem.connect(i=var_NE, j=[var_NE-1,(var_NE+var_sqrt)])
Syn_Mem_Mem.connect(i=var_SW, j=[var_SW+1,(var_SW-var_sqrt)])
Syn_Mem_Mem.connect(i=var_SE, j=[var_SE-1,(var_SE-var_sqrt)])
###############################################################################################
Syn_PC_Mem.connect(condition ='i==j')
Syn_Mem_RC.connect(condition ='i==j')
Syn_RC_RC.connect(condition ='i!=j')

Syn_PC_BC.connect(condition='i==j')
Syn_BC_RC.connect(condition='i==j')
###############################################################################################
Syn_PC_PC.wmax    = wmax_PC       
Syn_PC_PC.Apre    = Apre_PC       
Syn_PC_PC.Apost   = Apost_PC      
Syn_PC_PC.taupre  = taupre_PC     
Syn_PC_PC.taupost = taupost_PC    
###############################################################################################
Syn_Mem_Mem.wmax    = wmax_Mem       
Syn_Mem_Mem.Apre    = Apre_Mem       
Syn_Mem_Mem.Apost   = Apost_Mem      
Syn_Mem_Mem.taupre  = taupre_Mem     
Syn_Mem_Mem.taupost = taupost_Mem    
#####################################################################################

Syn_RC_RC.w = 'RC_k1*exp(RC_k2*((x_pre - x_post)**2 + (y_pre - y_post)**2))'

###############################################################################################
size_agent = 30

'''......................... main ................................'''

trial = -1
counter = -1
exploitation = 1

reward_ind = -1
I_rnd = np.random.random(N_neurons)

start_location = SG_loc[ind-1,0]   
goal_location  = SG_loc[ind-1,1]  

start_location_plt = np.zeros(trial_number)
goal_location_plt  = np.zeros(trial_number)

path_record = [0]*(trial_number)
reward_map = [0]*(trial_number)
reward_map[0] = np.zeros((var_sqrt,var_sqrt))

memory_map = [0]*(trial_number)
memory_map[0] = np.zeros((var_sqrt,var_sqrt))


obstacles = np.zeros(trial_number, dtype=object)  
obstacles[0]= np.array([-1]) 
barriers = np.array([-1]) 

start_replay = np.zeros(trial_number)
end_replay   = np.zeros(trial_number)
n_replay = 0

end_recall = np.zeros(trial_number)
n_recall = 0

FR_RC = []
replay_neurons_order = []
memory_neurons_order = []
memory_neurons = []

spikemon_replay = [0]*(trial_number)

while(trial<(trial_number-1)):    
    trial = trial + 1

    Syn_PC_PC.k   = 1     
    Syn_Mem_Mem.k = 0

    Syn_PC_Mem.w  = 0     
    received_reward = 0

    Syn_Mem_RC.w = 0
    Syn_PC_PC.w  = 0    

    if (trial == 0):       ## Exploration Mode
        print('Exploration Is Running ...')
        dir_rnd = 0
        location = start_location
        position = start_location
        robot_dir = -var_sqrt

        print(location)


        while True:
            location = navigation.Location_Func (location)  ## move through environment 

            position = np.append(position,location)  ## holding traversed path
            print(location)
            I_neuron = np.zeros(N_neurons)
            I_neuron [location] = I_agent 
            Place_Cell.I= I_neuron    ## input current to the place cells in random exploration mode
            run(run_agent)     ## simulating network
            run_time += run_agent

            if location == goal_location:
                break            

        I_neuron = np.zeros(N_neurons)
        Place_Cell.I= I_neuron    

    else:     ## Exploitation Mode
        print('Exploitation Is Running ...................... Trial ', trial)

        '********** changing the start location *********************************' 
        if exp_select == 0:
            obstacles[trial] = np.array([-1]) 

        elif exp_select == 1:
            if ind == 1:       
                if trial <= 1:
                    obstacles[trial] = np.array([-1])   
                elif trial >= 2:  
                    obstacles[trial] = np.array([19,35,21,20,28,36,37])    

            if ind == 2:        
                if trial <= 1:
                    obstacles[trial] = np.array([-1])   
                elif trial >= 2:  
                    obstacles[trial] = np.array([26,27,34,35,42,43,50,51])    

            if ind == 3:     
                if trial == 1:
                    obstacles[trial] = np.array([35,42,43])    
                elif trial == 2:
                    obstacles[trial] = np.array([25,33,41,42,27,35,43])   
                elif trial == 3:   
                    obstacles[trial] = np.array([26,27,35,43,51,50])              
                elif trial == 4:   
                    obstacles[trial] = np.array([27,28,29,35,43,51,50])       

            if ind == 4:      
                obstacles[trial] = np.array([51,52,53,45,46,38,30])     

            if ind == 5:     
                obstacles[trial] = np.array([42,43,35])    

        ###################################################################################################            
          
        elif exp_select == 2: 
            obstacles[trial] = np.array([-1])   
            if (trial == 1):
                start_location = start_location_new1
            elif (trial == 2):
                start_location = start_location_new2
            elif (trial == 3):
                start_location = start_location_new3
            elif (trial == 4):
                start_location = start_location_new4
        ###################################################################################################            
        FR_RC_trial = []

        location = start_location  
        position = start_location

        loc_saved = []
        
        previous_loc = 0
        location_tmp = -1
        position_tmp = [-1]

        tmp_break = 0
        tmp_reward_map = 0
        tmp_memory_map = 0

        while True:
            print(location)

            I_neuron = np.zeros(N_neurons)
            I_neuron [location.astype(numpy.int64)] = I_agent
            Place_Cell.I= I_neuron
            run(run_agent)
            run_time += run_agent
            '********** for memory and reward map *******************************************************************'
                
            predicted_loc = navigation.predicted_location(location, var_sqrt)
            possible_loc  = np.delete(predicted_loc,where(predicted_loc == location_tmp))
            path_overlap  = np.intersect1d(possible_loc, position) 
            possible_loc  = np.delete(possible_loc,where(possible_loc == path_overlap))
            #######################################################################################################
            spikemon_Mem  = SpikeMonitor(Memory,'v')
            spikemon_RC  = SpikeMonitor(Reward_Cell,'v')
            Syn_Mem_RC.w = pmt.w_Mem_RC

            run(run_RC)     
            run_time += run_RC

            activated_Mem = np.where(spikemon_Mem.count>=2)  
            activated_Mem = activated_Mem[0]

            #########################################################################################################################################

            SpikeCount_mem= spikemon_Mem.count[:]
            norm_SpikeCount_mem = (SpikeCount_mem - SpikeCount_mem.min()) / (SpikeCount_mem.max() - SpikeCount_mem.min())  

            if tmp_memory_map == 0:
                tmp_memory_map = 1
                memory_map[trial] = norm_SpikeCount_mem.reshape((var_sqrt, var_sqrt))

                first_spikes = {}
                for i, t_sim in zip(spikemon_Mem.i, spikemon_Mem.t):
                    if i not in first_spikes:
                        first_spikes[i] = t_sim

                memory_sorted_order = [idx for idx, _ in sorted(first_spikes.items(), key=lambda x: x[1])]
                memory_neurons_order.append(memory_sorted_order)

            #########################################################################################################################################

            I_neuron = np.zeros(N_neurons)
            Memory.I= I_neuron   

            ### ------------------ add barriers to the environment -------------------------------------------------------------- 
            
            barriers = obstacles[trial]

            barriers_overlap = np.intersect1d(barriers, possible_loc) 

            if barriers_overlap.any():
                if (trial >= 1):
                    I_neuron = np.zeros(N_neurons)
                    I_neuron [barriers_overlap] = I_barrier   
                    Boundary_Cell.I= I_neuron    
                    Syn_BC_RC.w = w_BC_RC
                run(run_barrier)
                run_time += run_barrier

            ### -----------------------------------------------------------------------------------------------------------------

            I_neuron = np.zeros(N_neurons)
            Boundary_Cell.I= I_neuron   

            Syn_BC_RC.w = 0

            I_neuron = np.zeros(N_neurons)
            Reward_Cell.I= I_neuron     
            Syn_Mem_RC.w = 0

            run_firing = run_time - run_firing

            SpikeCount_RC= spikemon_RC.count[:]

            norm_SpikeCount_RC = (SpikeCount_RC - SpikeCount_RC.min()) / (SpikeCount_RC.max() - SpikeCount_RC.min())

            FR_RC_trial.append(SpikeCount_RC)

            activated_RC = list(range(1, N_neurons+1))
            RC_spikes = np.vstack((activated_RC, SpikeCount_RC)) 

            if tmp_reward_map == 0:
                tmp_reward_map = 1
                reward_map[trial] = norm_SpikeCount_RC.reshape((var_sqrt, var_sqrt))
           
            #######################################################################################################

            path_spike = np.zeros((2,len(possible_loc)))
            for i in range(len(possible_loc)):
                path_spike[:,i] = RC_spikes[:,possible_loc[i]]

            max_RC_spikes = np.max(path_spike[1,:]).astype(int)
            max_RC_spikes_index =  np.where(path_spike[1,:]==max_RC_spikes) 

            location_tmp = location
            tmp = max_RC_spikes_index[0]
            location = possible_loc[int(tmp[0])]

            if tmp_break == 1:
                break
            if location == goal_location:
                tmp_break = 1

            '******************************************************************************************************'

            position = np.append(position,location)
            print('*************')

            if location in obstacles[trial]:
                print(location)
                print('Barrier Error ..............!!!!!!!!!!!!!!')

        FR_RC_tmp = np.mean(FR_RC_trial, axis=0).astype(int)
        FR_RC.append(FR_RC_tmp)


        memory_neurons.append(activated_Mem)
        ##################################################################################################

    '**** for replay --> transfer information from place cell to memory in a short duration ************************************'  

    spikemon_PC      = SpikeMonitor(Place_Cell,'v')   ## monitoring place cells spike activity
    
    Syn_PC_Mem.w  = pmt.w_PC_Mem
    Syn_Mem_Mem.w = 0

    start_replay[n_replay] = ceil(run_time/ms).astype(int)

    I_neuron = np.zeros(N_neurons)
    I_neuron [start_location] = I_replay
    Place_Cell.I= I_neuron    

    run(run_replay)
    run_time += run_replay

    end_replay[n_replay] = ceil(run_time/ms).astype(int)
    n_replay += 1

    spikemon_replay[trial] = spikemon_PC

    ###########################################################################################

    first_spikes = {}
    for i, t_sim in zip(spikemon_PC.i, spikemon_PC.t):
        if i not in first_spikes:
            first_spikes[i] = t_sim

    replay_sorted_order = [idx for idx, _ in sorted(first_spikes.items(), key=lambda x: x[1])]
    replay_neurons_order.append(replay_sorted_order)
    ###########################################################################################
    
    Syn_PC_Mem.w = 0
    Place_Cell.I= 0
    Syn_Mem_Mem.k = 0
    run(run_rest)    
    run_time += run_rest

    '****************************************************************************************************'
    start_location_plt [trial] = start_location
    goal_location_plt [trial] = goal_location
    path_record[trial]=position  


