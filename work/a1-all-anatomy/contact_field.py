"""Use precise source-mesh contact geometry locally and full-scene coarse geometry outside."""
from solve import Field,np,map_coordinates


class LocalContactField(Field):
    def __init__(self,base,path):
        super().__init__(path)
        assert np.array_equal(self.T,base.T),'Refinement must preserve every source transform'
        self.base=base;self.refinement_path=str(path)

    @staticmethod
    def values(field,points):
        grid=(points-field.lo)*field.scale
        clipped=grid.clip(0,np.array(field.d.shape)-1)
        return map_coordinates(field.d,clipped.reshape(-1,3).T,order=1,mode='nearest').reshape(points.shape[:-1])+np.linalg.norm((grid-clipped)/field.scale,axis=-1)

    def query_local(self,points):
        fine=self.values(self,points);coarse=self.values(self.base,points)
        cells=np.minimum((points-self.lo)*self.scale,(self.hi-points)*self.scale).min(-1)
        blend=np.clip(cells/2,0,1);blend=blend*blend*(3-2*blend)
        return fine*blend+coarse*(1-blend)

    def query(self,points,index):
        T=self.T[index];local=(points-T[:,None,:3,3])@T[:,:3,:3]
        return self.query_local(local)
