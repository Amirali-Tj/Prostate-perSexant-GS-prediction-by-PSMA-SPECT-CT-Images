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

    if len(pFolderName) > 5 :
        fullFolderName = container
    else :
        fullFolderName = os.path.join(container , pFolderName[0])

    
    try :
        os.makedirs(os.path.join("PSMA nii" , name , "Dicom"))
    except :
        pass


    for file in os.listdir(fullFolderName) :
        f = file.lower()
        if "ctacl" in f and ("2.5mm" in f or "1.25mm" in f) and ("75min" not in f): 
            shutil.copy(
                os.path.join(fullFolderName , file) ,
                os.path.join("PSMA nii" , name , "Dicom")
            )
        elif "irac" in f and "fov1" not in f :
            shutil.copy(
                os.path.join(fullFolderName , file) ,
                os.path.join("PSMA nii" , name , "Dicom")
            )