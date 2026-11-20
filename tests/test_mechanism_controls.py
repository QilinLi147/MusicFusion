import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from mechanisms_r1 import ControlledTriDistill
from lib.redesign_modules import ProtoAlign, ReliaPseudo

def module_controls():
    torch.manual_seed(71)
    out={v+'_logits':torch.randn(20,2,requires_grad=True) for v in ['mel','coch','fusion']}
    y=torch.arange(20)%2
    conf=ControlledTriDistill(warmup_epochs=0);conf.variant='confidence'
    l1,_=conf(out,y,7);l2,_=conf(out,1-y,7)
    assert torch.equal(l1,l2),'confidence-only routing read true labels'
    for variant in ['dynamic','fixed_fusion','fixed_mel','fixed_coch','bidirectional','confidence','hard_ce','smooth']:
        m=ControlledTriDistill(warmup_epochs=0);m.variant=variant
        loss,stats=m(out,y,7);assert torch.isfinite(loss)
        grads=torch.autograd.grad(loss,list(out.values()),retain_graph=True,allow_unused=True)
        assert any(g is not None and g.abs().sum()>0 for g in grads),variant
    feats={v+'_feat':torch.randn(20,7,requires_grad=True) for v in ['mel','coch','fusion']}
    proto=ProtoAlign(2,7);proto.update(feats['fusion_feat'],y)
    vals={}
    for variant in ['full','gdd','lsd','cosine']:
        proto.variant=variant;loss,_=proto(feats,y);assert torch.isfinite(loss);vals[variant]=float(loss.detach())
        torch.autograd.grad(loss,list(feats.values()),retain_graph=True)
    assert abs(vals['full']-.5*(vals['gdd']+vals['lsd']))<1e-6
    for variant in ['full','confidence','stability','unfiltered']:
        r=ReliaPseudo(20,2,[.5,.5],total_epochs=12,warmup_epochs=0,training_size=20,target_mode='agreement_consistency')
        r.variant=variant;r.initialize(torch.arange(20),torch.softmax(out['coch_logits'].detach(),1))
        for epoch in [0,1]:
            r.begin_epoch(epoch)
            loss,_=r(out['fusion_logits'],y,torch.arange(20),torch.softmax(out['coch_logits'].detach(),1),epoch=epoch,first_fusion_probs=torch.softmax(out['fusion_logits'].detach(),1))
            assert torch.isfinite(loss)
            if variant=='unfiltered' and epoch==1:assert int(r.last_batch_selected.sum())==20
            r.commit(torch.arange(20),torch.softmax(out['coch_logits'].detach(),1),step_succeeded=True);r.finalize_epoch(epoch)

if __name__ == "__main__":
    module_controls()
