"""Predeclared TriDistill controls; dynamic default delegates to released code."""
import torch
import torch.nn.functional as F
from lib.redesign_modules import TriDistill,_EDGES,_VIEWS

class ControlledTriDistill(TriDistill):
    variant='dynamic'
    smoothing=.1
    def forward(self,outputs,labels,epoch):
        if self.variant=='dynamic' or epoch<self.warmup_epochs or not self.enabled:
            return super().forward(outputs,labels,epoch)
        logits={v:outputs[v+'_logits'].float() for v in _VIEWS}
        if self.variant=='confidence':
            prob={v:F.softmax(logits[v]/self.temperature,dim=1) for v in _VIEWS}
            # No labels participate in this routing or its weights.
            margins={v:(2*prob[v].max(dim=1).values-1).clamp_min(0) for v in _VIEWS}
        else:prob,margins=self._probabilities_and_margins(logits,labels)
        zero=logits['fusion'].sum()*0.;num=zero;den=zero.detach().clone()
        stats={'td_active_edges':den.clone(),'td_weight_sum':den.clone()}
        for v in _VIEWS:stats['td_teacher_'+v]=den.clone()
        for left,right in _EDGES:
            ml,mr=margins[left],margins[right]
            active=torch.maximum(ml,mr)>0
            take_left=(ml>=mr) if self._priority[left]<self._priority[right] else (ml>mr)
            # All labelled controls keep the original Full active mask and weight.
            weight=torch.maximum(ml,mr).detach()*active.float()
            if self.variant.startswith('fixed_'):
                priority={'fixed_fusion':['fusion','mel','coch'], 'fixed_mel':['mel','coch','fusion'], 'fixed_coch':['coch','fusion','mel']}[self.variant]
                take_left=torch.full_like(active,priority.index(left)<priority.index(right))
            teacher=torch.where(take_left[:,None],prob[left],prob[right]).detach()
            student=torch.where(take_left[:,None],prob[right],prob[left])
            def skl(t,s):
                lt=t.clamp_min(self.eps).log();ls=s.clamp_min(self.eps).log()
                return .5*((t*(lt-ls)).sum(1)+(s*(ls-lt)).sum(1))*self.temperature**2
            if self.variant=='hard_ce':
                student_logits=torch.where(take_left[:,None],logits[right],logits[left])
                loss=F.cross_entropy(student_logits,labels,reduction='none')
            elif self.variant=='smooth':
                target=(1-self.smoothing)*F.one_hot(labels,2).float()+self.smoothing/2
                loss=skl(target.detach(),student)
            elif self.variant=='bidirectional':
                loss=.5*(skl(prob[left].detach(),prob[right])+skl(prob[right].detach(),prob[left]))
            else:loss=skl(teacher,student)
            num=num+(weight*loss).sum();den=den+weight.sum()
            stats['td_active_edges']+=active.float().sum()
            stats['td_active_edge_'+left+'_'+right]=active.float().sum().detach()
            stats['td_teacher_'+left]+=(active&take_left).float().sum()
            stats['td_teacher_'+right]+=(active&~take_left).float().sum()
        result=num/den.clamp_min(1.)
        stats['td_weight_sum']=den.detach();stats['td_loss']=result.detach()
        return result,{k:v.detach() for k,v in stats.items()}
