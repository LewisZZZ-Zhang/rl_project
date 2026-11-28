from pathlib import Path
import json,time,traceback
b=Path(__file__).resolve().parent.parent;o=b/'output';r=dict(status='running',started_at=time.time())
try:
 from huggingface_hub import snapshot_download
 from transformers import AutoTokenizer,AutoModel
 p=b/'assets/text_encoder'
 snapshot_download('sentence-transformers/all-MiniLM-L6-v2',local_dir=str(p),allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt'],token=False)
 tokenizer=AutoTokenizer.from_pretrained(str(p),local_files_only=True);model=AutoModel.from_pretrained(str(p),local_files_only=True)
 model.eval();x=tokenizer(['close the microwave'],return_tensors='pt')
 import torch
 with torch.no_grad():shape=list(model(**x).last_hidden_state.shape)
 r.update(status='completed',model='sentence-transformers/all-MiniLM-L6-v2',token_feature_shape=shape,parameters=sum(p.numel() for p in model.parameters()))
except BaseException:r.update(status='failed',error=traceback.format_exc())
r['finished_at']=time.time();p=o/'prepare-text-terminal.tmp';p.write_text(json.dumps(r,indent=2));p.replace(o/'prepare-text-terminal.json')
