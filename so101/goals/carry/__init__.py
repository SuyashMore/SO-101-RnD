from so101.goals.carry.cost import Cost
from so101.goals.carry.dense import Dense
from so101.goals.carry.goal import CarryGoal
from so101.goals.carry.sparse import Sparse
from so101.goals.carry.staged import Staged

CarryGoal.rewards = dict(sparse=Sparse, dense=Dense, cost=Cost, staged=Staged)
