import os
import shutil

mainPath = "PSMA nii"
noSpectPatients = []
for p in os.listdir(mainPath) :

    for file in os.listdir(os.path.join(mainPath , p)) :
        if "Oncology" in file :
            break
    else :
        noSpectPatients.append(p)

