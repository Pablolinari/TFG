import torch 
from torch import nn
from model import build_efficientNet,build_resnet18
from data import HammImageDataset ,get_transforms
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
import numpy as np
def load_model(path,device):
    model_params = torch.load(path,map_location=device)

    model = build_resnet18(num_classes=len(model_params["classes"]),pretrained=False)
    model.load_state_dict(model_params["state_dict"])
    model.to(device).eval()

    return model,model_params["classes"],model_params["idx_test"]
    
@torch.no_grad()
def extract_embeddings(model,loader,device):
    model.eval()
    fc=model.fc
    model.fc=nn.Identity()
    feats,labels =[],[]

    for x, y in loader:
        feats.append(model(x.to(device)).cpu())
        labels.append(y)
    model.fc=fc
    return torch.cat(feats).numpy(),torch.cat(labels).numpy()



## clacular estadisticas de cada clase
## covarianza , media y numero de muestras 
## veo cada embeding como un punto en un espacio de 512 dimensiones ???

def class_stats(feats,labels,n_classes,pca_dim=10):
    pca = PCA(n_components=pca_dim).fit_transform(feats)
    mean,covariance,number_samples = [],[],[]
    eps=1e-3
    for cl in range(n_classes):
        pcacl=pca[labels==cl]
        mean.append(pcacl.mean(axis=0))
        ## ver como clacular la coverianza para que sea invertible ,
        ## ver si usar LedoitWolf para calcular covarianza
        auxcov=np.cov(pcacl,rowvar=False)
        covariance.append(auxcov+ eps*np.eye(pca_dim))

        ##numero de muestras
        number_samples.append(len(pcacl))

    return np.array(mean),np.array(covariance),np.array(number_samples)


def distance_matrix(mean,covariance,distance):
    n_classes = len(mean)
    matrix = np.zeros(shape=[n_classes,n_classes])
    
    for i in range(0,len(matrix)):
        for j in range(0,len(matrix)):
            if i >j:
                dist = distance(mean[i],covariance[i],mean[j],covariance[j])
                matrix[i,j]=dist
                
    return matrix
    

## implementar distancias para ver distancias entre clases
