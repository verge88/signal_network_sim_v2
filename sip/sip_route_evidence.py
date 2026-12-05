"""Synthetic routing plane and independently sampled master/control evidence.

A coarse three-destination model is added alongside (not a replacement for)
the original aggregate SIP transaction model. No scenario identity, actual
cause, installed/desired latent state or exact traffic count is exported
to the classifier. Configuration retrieval and traffic sampling are noisy,
fallible observations. This is not a real SBC or cryptographic attestation.
"""
import numpy as np
from sip_fault_sim import FaultType
from sip_fault_robust import RobustSimulator,RobustTraffic,generate_robust
from sip_sim_v4_claude import NodeType,NormalEventType
from sip_fault_stable_pairs import CAPACITIES
from sip_fault_temporal_pairs import PAIR_SPLITS

FLOW=("route_sample_count","route_flow_available","route_external_fraction",
      "route_policy_residual","route_policy_z","route_expected_alternate")
CONFIG=("route_config_available","route_config_age","route_config_policy_residual",
        "route_config_external_fraction","route_runtime_residual","route_runtime_z")
ROUTE_FEATURES=FLOW+CONFIG


def distribution_shift(p,weight):
    """Move a fraction of traffic toward an out-of-policy destination."""
    return (1-weight)*p+weight*np.array([0.,0.,1.])


def compare_distribution(a,b,n):
    residual=float(np.abs(a-b).sum()/2)
    # Finite-sample standardized discrepancy, not an exact p-value.
    z=float(np.sqrt(np.sum((a-b)**2/np.maximum(b*(1-b)/max(n,1),.0025))))
    return residual,z


class RoutingTraffic(RobustTraffic):
    def __init__(self,topology,config,active,offset,profile):
        super().__init__(topology,config,active,offset)
        self.route_rng=np.random.default_rng(config.seed+181000)
        self.profile=profile
        self.events=()
        self.mechanisms={}
        self.installed_history={}

    def config_path(self,key,prob):
        # One mechanism per incident, not independent per observation.
        if key not in self.mechanisms:
            self.mechanisms[key]=bool(self.route_rng.random()<prob)
        return self.mechanisms[key]

    def generate_node_traffic(self,node,interval_idx,override_params=None):
        traffic=super().generate_node_traffic(node,interval_idx,override_params)
        if node.node_type!=NodeType.PROXY:
            traffic.update({k:np.nan for k in ROUTE_FEATURES})
            traffic["route_flow_available"]=traffic["route_config_available"]=0
            return traffic
        rng=self.route_rng
        sid=node.node_id
        reroute=any(e.event_type==NormalEventType.REROUTE and sid in e.target_nodes
                    for e in self.events)
        # Both routes inside the approved policy are legitimate; benign
        # rerouting changes the reference distribution.
        desired=np.array([.35,.648,.002] if reroute else [.8,.198,.002])
        installed=desired.copy()
        runtime=0.
        f=self.active.get(sid)
        pf,pa=(.8,.2) if self.profile=="standard" else (.5,.5)
        if f is not None and f.fault_type==FaultType.ROUTING_MISCONFIG:
            w=.25*f.severity
            if self.config_path(("fault",sid,f.start_interval),pf):
                installed=distribution_shift(installed,w)
            else:
                runtime=1-(1-runtime)*(1-w)
        # The same forwarding mechanism can arise from either cause:
        # e.g. accidental runtime defect or malicious configuration change.
        # Both are included in training; ambiguous profile equalizes odds.
        redirect=float((override_params or {}).get("covert_redirect",0.))
        if redirect>0:
            onset=node.compromised_since if node.compromised_since is not None else interval_idx
            if self.config_path(("redirect",sid,onset),pa):
                installed=distribution_shift(installed,redirect)
            else:
                runtime=1-(1-runtime)*(1-redirect)
        effective=distribution_shift(installed,runtime)
        # Small route-selection noise applies to every cause, including normal.
        actual=.98*effective+.02*rng.dirichlet(np.array([8.,2.,.15]))
        actual/=actual.sum()
        history=self.installed_history.setdefault(sid,[])
        history.append(installed.copy())
        if len(history)>4:
            del history[:-4]
        drop=.015 if self.profile=="standard" else .10
        flow_ok=rng.random()>=drop
        cfg_ok=rng.random()>=drop
        stale=cfg_ok and rng.random()<(.02 if self.profile=="standard" else .12)
        age=min(len(history)-1,2) if stale else 0
        cfg=history[-1-age].copy()
        # Coarse sampled distribution from the independently retrieved
        # installed table, with measurement uncertainty.
        cfg=rng.multinomial(120,cfg)/120 if cfg_ok else None
        path=self.topo.get_path(sid,node.master_id)
        survival=1-self.topo.path_loss(path)
        # No packet forwarding evidence when the service is silent.
        n=int(rng.binomial(max(0,int(traffic.get("invite_count",0))),
                          np.clip(.25*survival,0,1))) if flow_ok else 0
        observed=rng.multinomial(n,actual)/n if n>=8 else None
        flow_res,flow_z=compare_distribution(observed,desired,n) if observed is not None else (np.nan,np.nan)
        cfg_res=compare_distribution(cfg,desired,120)[0] if cfg_ok and age==0 else np.nan
        run_res,run_z=(compare_distribution(observed,cfg,n)
                      if observed is not None and cfg_ok and age==0 else (np.nan,np.nan))
        traffic.update(route_sample_count=float(n) if flow_ok else np.nan,
            route_flow_available=int(flow_ok),route_external_fraction=float(observed[2]) if observed is not None else np.nan,
            route_policy_residual=flow_res,route_policy_z=flow_z,
            route_expected_alternate=float(desired[1]),
            route_config_available=int(cfg_ok),route_config_age=float(age) if cfg_ok else np.nan,
            route_config_policy_residual=cfg_res,
            route_config_external_fraction=float(cfg[2]) if cfg_ok and age==0 else np.nan,
            route_runtime_residual=run_res,route_runtime_z=run_z)
        return traffic


class RoutingSimulator(RobustSimulator):
    def __init__(self,config,attacks,events,faults,offset=0,route_profile="standard",**kwargs):
        super().__init__(config,attacks,events,faults,offset=offset,**kwargs)
        self.traffic_gen=RoutingTraffic(self.topology,config,self.active_faults,offset,route_profile)

    def _apply_maintenance(self,active_events):
        super()._apply_maintenance(active_events)
        self.traffic_gen.events=tuple(active_events)

    def _build_record(self,t,sid,node,master_id,true_traffic,cu_result,attack_type,event_type):
        row=super()._build_record(t,sid,node,master_id,true_traffic,cu_result,attack_type,event_type)
        row.update({k:true_traffic[k] for k in ROUTE_FEATURES})
        return row


def generate_route(seed,split,exclude=None,profile="standard"):
    cap=CAPACITIES[split][seed%len(CAPACITIES[split])]
    return generate_robust(seed,"unseen" if split=="test" else "development_all",
        intervals=760,evidence=True,exclude_fault=exclude,mixed_pairs=PAIR_SPLITS[split],
        shift_override=split=="test" or seed%2==0,capacity_override=cap,
        simulator_class=RoutingSimulator,simulator_kwargs={"route_profile":profile})
