import config as C
import nn_filter as NF
import nn_assoc as NA
import data as D
import evaluate as E
import config as C
import nn_filter2 as NF2
import evaluate as E
import nn_assoc as NA
import plots as P

if __name__ == "__main__":
    
    E.stats()
    P.all_plots()                       # всё → results/<профиль>/plots/
    P.track_example("CV→CA→CV", seed=5) # другой пример — другой seed
    P.scene_example("eglc", seed=3, K=6)