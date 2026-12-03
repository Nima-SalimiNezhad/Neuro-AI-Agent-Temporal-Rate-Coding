# path_def 
'''......................... imports ................................'''
import numpy as np

'''......................... local imports ................................'''
import parameters as pmt

'''......................... main ................................'''
dir_rnd = 0
np.random.seed(pmt.rand_seed)

var_sqrt = pmt.var_sqrt

var_N  = pmt.var_N
var_W  = pmt.var_W
var_E  = pmt.var_E
var_S  = pmt.var_S
var_C  = pmt.var_C
var_NW = pmt.var_NW
var_NE = pmt.var_NE
var_SW = pmt.var_SW
var_SE = pmt.var_SE

dir_NW = pmt.dir_NW
dir_SW = pmt.dir_SW
dir_NE = pmt.dir_NE
dir_SE = pmt.dir_SE
dir_N  = pmt.dir_N
dir_S  = pmt.dir_S
dir_W  = pmt.dir_W
dir_E  = pmt.dir_E
dir_C  = pmt.dir_C


def next_location(location, dir_rnd, var_sqrt): ## determine next location
    if dir_rnd == 0:
        location += 1
    elif dir_rnd == 1:
        location -= var_sqrt
    elif dir_rnd == 2:
        location -= 1
    elif dir_rnd == 3:
        location += var_sqrt
    return location

def uni_direction(input_dir,target_dir):    ## preventing go backward
    if input_dir == 0:
        output_dir = np.delete(target_dir, np.where(target_dir == 2))
    elif input_dir == 1:
        output_dir = np.delete(target_dir, np.where(target_dir == 3))
    elif input_dir == 2:
        output_dir = np.delete(target_dir, np.where(target_dir == 0))
    elif input_dir == 3:
        output_dir = np.delete(target_dir, np.where(target_dir == 1))
    return output_dir

def Location_Func(location):

    global dir_rnd

    if location == var_NW:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_NW)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)

    elif location in var_N:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_N)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)

    elif location == var_NE:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_NE)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)

    elif location in var_W:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_W)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)

    elif location in var_C:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_C)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)

    elif location in var_E:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_E)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)

    elif location == var_SW:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_SW)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)

    elif location in var_S:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_S)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)

    elif location == var_SE:
        dir_previous = dir_rnd
        dir_tmp = uni_direction(dir_previous,dir_SE)
        dir_rnd = np.random.choice(dir_tmp)
        location_new = next_location(location,dir_rnd,var_sqrt)
    
    return location_new
            
def predicted_location(location, var_sqrt):
    x_loc = location %  var_sqrt
    y_loc = location // var_sqrt
    if location == var_NW:
        val_1 = (var_sqrt*(y_loc))   + (x_loc+1)
        val_2 = (var_sqrt*(y_loc+1)) + (x_loc)
        position = [val_1 , val_2]

    elif location in var_N:
        val_1 = (var_sqrt*(y_loc))   + (x_loc+1)
        val_2 = (var_sqrt*(y_loc))   + (x_loc-1)
        val_3 = (var_sqrt*(y_loc+1)) + (x_loc)
        position = [val_1 , val_2, val_3]

    elif location == var_NE:
        val_1 = (var_sqrt*(y_loc))   + (x_loc-1)
        val_2 = (var_sqrt*(y_loc+1)) + (x_loc)
        position = [val_1 , val_2]

    elif location in var_W:
        val_1 = (var_sqrt*(y_loc))   + (x_loc+1)
        val_2 = (var_sqrt*(y_loc+1)) + (x_loc)
        val_3 = (var_sqrt*(y_loc-1)) + (x_loc)
        position = [val_1 , val_2, val_3]

    elif location in var_C:
        val_1 = (var_sqrt*(y_loc))   + (x_loc+1)
        val_2 = (var_sqrt*(y_loc))   + (x_loc-1)
        val_3 = (var_sqrt*(y_loc+1)) + (x_loc)
        val_4 = (var_sqrt*(y_loc-1)) + (x_loc)
        position = [val_1 , val_2, val_3, val_4]

    elif location in var_E:
        val_1 = (var_sqrt*(y_loc))   + (x_loc-1)
        val_2 = (var_sqrt*(y_loc+1)) + (x_loc)
        val_3 = (var_sqrt*(y_loc-1)) + (x_loc)
        position = [val_1 , val_2, val_3]

    elif location == var_SW:
        val_1 = (var_sqrt*(y_loc))   + (x_loc+1)
        val_2 = (var_sqrt*(y_loc-1)) + (x_loc)
        position = [val_1 , val_2]

    elif location in var_S:
        val_1 = (var_sqrt*(y_loc))   + (x_loc+1)
        val_2 = (var_sqrt*(y_loc))   + (x_loc-1)
        val_3 = (var_sqrt*(y_loc-1)) + (x_loc)
        position = [val_1 , val_2, val_3]

    elif location == var_SE:
        val_1 = (var_sqrt*(y_loc))   + (x_loc-1)
        val_2 = (var_sqrt*(y_loc-1)) + (x_loc)
        position = [val_1 , val_2]

    return position
