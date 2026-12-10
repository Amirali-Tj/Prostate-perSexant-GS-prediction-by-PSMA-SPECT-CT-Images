import subprocess as sub
import nibabel as nib
import numpy as np
import os
import shutil

mainPath = "PSMA"
for name in os.listdir(mainPath) :

    if os.path.exists(os.path.join(mainPath , name , "PSMA")) :
        container = os.path.join(mainPath , name , "PSMA")

    elif os.path.exists(os.path.join(mainPath , name , "psma")) :
        container = os.path.join(mainPath , name , "psma")

    elif os.path.exists(os.path.join(mainPath , name , "BONE & PSMA")) :
        container = os.path.join(mainPath , name , "BONE & PSMA")

    pFolderName    = os.listdir(container)

    if len(pFolderName) == 5 :
        fullFolderName = os.path.join(container , pFolderName[0])
        print(name)
    else :
        continue

    try :
        os.mkdir(os.path.join("PSMA nii" , name))
    except :
        pass


    for file in os.listdir(fullFolderName) :
        if "CTACL" in file :
            shutil.copy(
                os.path.join(fullFolderName , file) ,
                os.path.join("PSMA nii" , name)
            )
        elif "IRAC" in file :
            shutil.copy(
                os.path.join(fullFolderName , file) ,
                os.path.join("PSMA nii" , name)
            )