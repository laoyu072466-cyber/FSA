"""Present training question order from its hashed group archive to the unchanged independent calculations."""
import numpy as np
import independent
from common import readz,pin,assets
def main():
    tr=assets()['splits']['gsm8k_train'];binding=pin(tr['binding']);group=readz(pin(tr['group']),'candidate_question','candidate_index','questions');idx=readz(binding,'problem_id','candidate_index')
    assert np.array_equal(idx['problem_id'].astype(str),group['candidate_question'].astype(str)) and np.array_equal(idx['candidate_index'],group['candidate_index'])
    assert set(group['questions'].astype(str))==set(idx['problem_id'].astype(str)) and len(group['questions'])==1701
    def read_original(file,*keys):
        if file==binding and 'questions' in keys:
            values=readz(file,*[k for k in keys if k!='questions']);values['questions']=group['questions'];return values
        return readz(file,*keys)
    independent.readz=read_original
    independent.main()
if __name__=='__main__':main()
