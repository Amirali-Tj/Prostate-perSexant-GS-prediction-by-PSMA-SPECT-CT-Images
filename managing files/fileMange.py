import os
import shutil

mainPath = "PSMA nii"

for p in os.listdir(mainPath) :

    try :
        os.mkdir(os.path.join(mainPath , p , "Dicom"))
    except :
        pass
    
    for file in os.listdir(os.path.join(mainPath , p)) :
        shutil.move(
              os.path.join(mainPath , p , file) ,
              os.path.join(mainPath , p , "Dicom")
        )