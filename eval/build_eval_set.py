"""Hand-written evaluation set over the Kubernetes Concepts docs (commit in data/SOURCE_COMMIT).

Each item: question, ground-truth answer, key_facts (all must appear in a correct answer; "a|b" means
either), evidence passages (verbatim from the cleaned docs; whitespace-insensitive), a style tag
  lexical  - the question reuses the exact identifier / flag / number wording (favours BM25)
  semantic - the question paraphrases the docs and avoids their key terms (favours dense retrieval)
and `answerable`. Unanswerable questions are on-topic-sounding but not covered by the corpus.

    python eval/build_eval_set.py   -> eval/qa.jsonl (fails loudly if any evidence span is not found)
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.ingest import read_docs

W = "workloads/"
QA = [
    # ---- workloads: pods ----
    ("q01", "lexical", "What is the default terminationGracePeriodSeconds for a Pod?",
     "30 seconds.", ["30 seconds"],
     [(W + "pods/pod-termination.md", "The default `terminationGracePeriodSeconds` setting is 30 seconds.")]),
    ("q02", "semantic", "If a container keeps crashing, what is the longest the kubelet will wait between restart attempts?",
     "The exponential back-off (10s, 20s, 40s, ...) is capped at 300 seconds (5 minutes).", ["300 seconds|5 minutes|five minutes"],
     [(W + "pods/pod-lifecycle.md", "the kubelet restarts them with an exponential backoff delay (10s, 20s, 40s, …), that is capped at 300 seconds (5 minutes)")]),
    ("q03", "semantic", "How long must a container run without problems before its crash back-off timer is reset?",
     "10 minutes.", ["10 minutes"],
     [(W + "pods/pod-lifecycle.md", "Once a container has executed for 10 minutes without any problems, the kubelet resets the restart backoff timer for that container.")]),
    ("q04", "lexical", "What does the Pending phase of a Pod mean?",
     "The Pod has been accepted by the cluster but one or more containers are not yet set up and ready to run, including time waiting to be scheduled.",
     ["accepted", "scheduled|not been set up|made ready"],
     [(W + "pods/pod-lifecycle.md", "`Pending` | The Pod has been accepted by the Kubernetes cluster, but one or more of the containers has not been set up and made ready to run.")]),
    ("q05", "semantic", "Can a debugging container that I inject into a running Pod be restarted automatically, and should I build apps with it?",
     "No. Ephemeral containers lack resource/execution guarantees and are never automatically restarted, so they are not appropriate for building applications.",
     ["never automatically restarted|never be automatically restarted|not appropriate"],
     [(W + "pods/ephemeral-containers.md", "Ephemeral containers differ from other containers in that they lack guarantees for resources or execution, and they will never be automatically restarted, so they are not appropriate for building applications.")]),
    ("q06", "semantic", "In what order do a Pod's setup containers run before the main application starts?",
     "Init containers run to completion one at a time: each must complete successfully before the next one starts.",
     ["complete successfully before the next|run to completion"],
     [(W + "pods/init-containers.md", "Each init container must complete successfully before the next one starts.")]),
    ("q07", "lexical", "What restartPolicy do sidecar containers use?",
     "Sidecar containers ignore the Pod-level restartPolicy and use their own container-level restartPolicy, which is always Always.",
     ["always"],
     [(W + "pods/pod-lifecycle.md", "They use their own container-level `restartPolicy` field, which is always set to `Always`")]),
    ("q08", "lexical", "What are the three Pod QoS classes?",
     "Guaranteed, Burstable and BestEffort.", ["guaranteed", "burstable", "besteffort"],
     [(W + "pods/pod-qos.md", "The possible QoS classes are `Guaranteed`, `Burstable`, and `BestEffort`.")]),
    ("q09", "semantic", "When a node runs short of resources, which pods get kicked off first according to their quality-of-service class?",
     "BestEffort Pods are evicted first, then Burstable, and Guaranteed last.", ["besteffort"],
     [(W + "pods/pod-qos.md", "When a Node runs out of resources, Kubernetes will first evict `BestEffort` Pods running on that Node, followed by `Burstable` and finally `Guaranteed` Pods.")]),
    ("q10", "semantic", "What happens to a container when its health check that detects deadlocks keeps failing?",
     "If the liveness probe fails, the kubelet kills the container and it is subjected to its restart policy.",
     ["kill|restart"],
     [(W + "pods/pod-lifecycle.md", "Liveness probes determine when to restart a container.")]),
    ("q11", "lexical", "What does a PodDisruptionBudget limit?",
     "The number of Pods of a replicated application that are down simultaneously from voluntary disruptions.",
     ["voluntary disruptions", "down simultaneously|number of pods"],
     [(W + "pods/disruptions.md", "A PDB limits the number of Pods of a replicated application that are down simultaneously from voluntary disruptions.")]),
    # ---- workloads: controllers ----
    ("q12", "lexical", "What is the default .spec.backoffLimit of a Job?",
     "6 (unless backoffLimitPerIndex is set, in which case it defaults to MaxInt32).", ["6"],
     [(W + "controllers/job.md", "The `.spec.backoffLimit` is set by default to 6")]),
    ("q13", "semantic", "When a batch task's pods keep failing, how is the delay before the controller recreates them bounded?",
     "Failed Job Pods are recreated with exponential back-off (10s, 20s, 40s ...) capped at ten minutes.", ["ten minutes|10 minutes"],
     [(W + "controllers/job.md", "Failed Pods associated with the Job are recreated by the Job controller with an exponential back-off delay (10s, 20s, 40s ...) capped at ten minutes.")]),
    ("q14", "lexical", "Which restart policies are valid for Pods created by a Job?",
     "OnFailure or Never.", ["onfailure", "never"],
     [(W + "controllers/job.md", "`Job` is *only* appropriate for pods with `RestartPolicy` equal to `OnFailure` or `Never`.")]),
    ("q15", "lexical", "What happens if a CronJob has more than 100 missed schedules?",
     "The controller records a TooManyMissedTimes warning event and still starts a Job for the most recent missed schedule.",
     ["toomanymissedtimes"],
     [(W + "controllers/cron-jobs.md", "If there are more than 100 missed schedules, it records a `TooManyMissedTimes` Warning Event")]),
    ("q16", "lexical", "What is the default value of maxUnavailable in a Deployment rolling update?",
     "25%.", ["25%"],
     [(W + "controllers/deployment.md", "The value cannot be 0 if `.spec.strategy.rollingUpdate.maxSurge` is 0. The default value is 25%.")]),
    ("q17", "semantic", "How are the hostnames of the replicas of a stateful application formed?",
     "From the StatefulSet name and the Pod's ordinal: $(statefulset name)-$(ordinal), e.g. web-0, web-1.",
     ["ordinal"],
     [(W + "controllers/statefulset.md", "The pattern for the constructed hostname is `$(statefulset name)-$(ordinal)`.")]),
    ("q18", "lexical", "What is the default Pod Management Policy of a StatefulSet?",
     "OrderedReady.", ["orderedready"],
     [(W + "controllers/statefulset.md", "the default Pod Management Policy (`OrderedReady`)")]),
    ("q19", "semantic", "Which workload object makes sure every machine in the cluster runs one copy of a pod, such as a log collector?",
     "A DaemonSet ensures that all (or some) nodes run a copy of a Pod.", ["daemonset"],
     [(W + "controllers/daemonset.md", "A _DaemonSet_ ensures that all (or some) Nodes run a copy of a Pod.")]),
    ("q20", "lexical", "What is the only allowed value for .spec.template.spec.restartPolicy in a ReplicaSet?",
     "Always, which is also the default.", ["always"],
     [(W + "controllers/replicaset.md", "the only allowed value is `Always`, which is the default.")]),
    ("q21", "semantic", "How does the horizontal autoscaler calculate how many replicas it wants?",
     "desiredReplicas = ceil(currentReplicas × currentMetricValue / desiredMetricValue).",
     ["currentreplicas|current replicas", "ceil"],
     [(W + "autoscaling/horizontal-pod-autoscale.md", "the HorizontalPodAutoscaler controller operates on the ratio between desired metric value and current metric value")]),
    ("q22", "lexical", "What is the default of --horizontal-pod-autoscaler-initial-readiness-delay?",
     "30 seconds.", ["30 seconds"],
     [(W + "autoscaling/horizontal-pod-autoscale.md", "This value is configured with the `--horizontal-pod-autoscaler-initial-readiness-delay` command line option, and its default is 30 seconds.")]),
    # ---- services & networking ----
    ("q23", "lexical", "What is the default port range for NodePort Services?",
     "30000-32767, set by --service-node-port-range.", ["30000-32767"],
     [("services-networking/service.md", "the Kubernetes control plane allocates a port from a range specified by `--service-node-port-range` flag (default: 30000-32767).")]),
    ("q24", "semantic", "When using the default range for node-level service ports, how is it split to reduce collisions between manually chosen and automatically assigned ports?",
     "Static band 30000-30085 and dynamic band 30086-32767.", ["30000-30085", "30086-32767"],
     [("services-networking/service.md", "Static band: 30000-30085")]),
    ("q25", "lexical", "How many endpoints does an EndpointSlice hold by default, and what is the maximum it can be configured to?",
     "No more than 100 by default; configurable with --max-endpoints-per-slice up to 1000.", ["100", "1000"],
     [("services-networking/endpoint-slices.md", "By default, the control plane creates and manages EndpointSlices to have no more than 100 endpoints each. You can configure this with the `--max-endpoints-per-slice` kube-controller-manager flag, up to a maximum of 1000.")]),
    ("q26", "semantic", "How can I point an in-cluster service name at a hostname outside the cluster without any proxying?",
     "Use a Service of type ExternalName; cluster DNS returns a CNAME record for the external hostname and no proxying is set up.",
     ["externalname|cname"],
     [("services-networking/service.md", "The mapping configures your cluster's DNS server to return a `CNAME` record with that external hostname value. No proxying of any kind is set up.")]),
    ("q27", "lexical", "What DNS name does a normal Service get?",
     "An A/AAAA record of the form my-svc.my-namespace.svc.cluster-domain.example that resolves to the Service's cluster IP.",
     ["my-svc.my-namespace.svc"],
     [("services-networking/dns-pod-service.md", "\"Normal\" (not headless) Services are assigned DNS A and/or AAAA records, depending on the IP family or families of the Service, with a name of the form `my-svc.my-namespace.svc.cluster-domain.example`.")]),
    ("q28", "semantic", "When a service has no virtual IP, what does its DNS name resolve to?",
     "For headless Services the DNS record resolves to the set of IPs of all the Pods selected by the Service.",
     ["set of ips|ips of all the pods|pods selected"],
     [("services-networking/dns-pod-service.md", "Headless Services (without a cluster IP) are also assigned DNS A and/or AAAA records")]),
    ("q29", "lexical", "What happens to an Ingress path that does not specify a pathType?",
     "It fails validation; every path must have a path type (ImplementationSpecific, Exact or Prefix).", ["fail validation"],
     [("services-networking/ingress.md", "Paths that do not include an explicit `pathType` will fail validation.")]),
    ("q30", "semantic", "If no network rules select a pod, what traffic restrictions apply to it?",
     "None: by default a pod is non-isolated for egress and ingress, so all connections are allowed.",
     ["non-isolated|not isolated|all .* allowed|no restrictions"],
     [("services-networking/network-policies.md", "The alternative, \"non-isolated for $direction\", means that no restrictions apply in the stated direction.")]),
    ("q31", "semantic", "Which components hand out addresses to Pods and to Services in a cluster?",
     "The network plugin assigns Pod IPs; the kube-apiserver assigns Service IPs (and the kubelet or cloud-controller-manager assign Node IPs).",
     ["network plugin", "kube-apiserver"],
     [("cluster-administration/networking.md", "The network plugin is configured to assign IP addresses to Pods.")]),
    # ---- configuration ----
    ("q32", "lexical", "What is the maximum size of data in a ConfigMap?",
     "1 MiB.", ["1 mib|1mib"],
     [("configuration/configmap.md", "The data stored in a ConfigMap cannot exceed 1 MiB.")]),
    ("q33", "semantic", "Is there a cap on how large a single piece of confidential data object can be, and why?",
     "Individual Secrets are limited to 1MiB to discourage very large Secrets that could exhaust API server and kubelet memory.",
     ["1 mib|1mib"],
     [("configuration/secret.md", "Individual Secrets are limited to 1MiB in size.")]),
    ("q34", "semantic", "Are passwords stored as Kubernetes Secrets encrypted at rest out of the box?",
     "No. By default Secrets are stored unencrypted in the API server's data store (etcd).", ["unencrypted"],
     [("configuration/secret.md", "Kubernetes Secrets are, by default, stored unencrypted in the API server's underlying data store (etcd).")]),
    ("q35", "lexical", "Once a ConfigMap is marked immutable, can it be changed back?",
     "No. It is not possible to revert the change or mutate data/binaryData; you can only delete and recreate it.",
     ["not possible|cannot|delete"],
     [("configuration/configmap.md", "Once a ConfigMap is marked as immutable, it is _not_ possible to revert this change nor to mutate the contents of the `data` or the `binaryData` field.")]),
    ("q36", "lexical", "What does a LimitRange constrain?",
     "The resource allocations (limits and requests) that can be specified for each applicable object kind, such as Pod or PersistentVolumeClaim, in a namespace.",
     ["limits", "requests"],
     [("policy/limit-range.md", "A LimitRange is a policy to constrain the resource allocations (limits and requests) that you can specify for each applicable object kind (such as Pod or PersistentVolumeClaim) in a namespace.")]),
    ("q37", "semantic", "How can an administrator stop one team from consuming more than its fair share of a shared cluster's resources?",
     "With a ResourceQuota, which limits aggregate resource consumption (and object counts) per namespace.",
     ["resourcequota|resource quota"],
     [("policy/resource-quotas.md", "A resource quota, defined by a ResourceQuota object, provides constraints that limit aggregate resource consumption per namespace.")]),
    # ---- storage ----
    ("q38", "lexical", "What access modes can a PersistentVolumeClaim request?",
     "ReadWriteOnce, ReadOnlyMany, ReadWriteMany or ReadWriteOncePod.",
     ["readwriteonce", "readonlymany", "readwritemany", "readwriteoncepod"],
     [("storage/persistent-volumes.md", "they can be mounted ReadWriteOnce, ReadOnlyMany, ReadWriteMany, or ReadWriteOncePod")]),
    ("q39", "semantic", "Should I still use the reclaim policy that scrubs a volume and makes it available again? What is recommended instead?",
     "No: the Recycle reclaim policy is deprecated; dynamic provisioning is recommended instead.", ["deprecated", "dynamic provisioning"],
     [("storage/persistent-volumes.md", "The `Recycle` reclaim policy is deprecated. Instead, the recommended approach is to use dynamic provisioning.")]),
    ("q40", "semantic", "Why is it better to delay creating a pod's temporary volume until the pod is tentatively placed on a node?",
     "With WaitForFirstConsumer binding the scheduler is free to choose a suitable node for the Pod.",
     ["waitforfirstconsumer|free to choose"],
     [("storage/ephemeral-volumes.md", "The latter is recommended for generic ephemeral volumes because then the scheduler is free to choose a suitable node for the Pod.")]),
    ("q41", "lexical", "How are memory-backed volumes such as emptyDir with medium: Memory implemented on Linux, and can they be swapped?",
     "They use a tmpfs filesystem and their contents should stay in memory, not be swapped to disk.", ["tmpfs"],
     [("cluster-administration/swap-memory-management.md", "memory-backed volumes (such as `secret` volume mounts, or `emptyDir` with `medium: Memory`) are implemented with a `tmpfs` filesystem.")]),
    # ---- scheduling ----
    ("q42", "lexical", "What are the allowed values for the effect field of a taint?",
     "NoExecute, NoSchedule and PreferNoSchedule.", ["noexecute", "noschedule", "prefernoschedule"],
     [("scheduling-eviction/taint-and-toleration.md", "The allowed values for the `effect` field are:")]),
    ("q43", "lexical", "What is the maximum value a user-defined PriorityClass can have?",
     "1 billion (1000000000); larger values are reserved for built-in system priority classes.", ["1 billion|1000000000|1,000,000,000"],
     [("scheduling-eviction/pod-priority-preemption.md", "A PriorityClass object can have any 32-bit integer value smaller than or equal to 1 billion.")]),
    ("q44", "semantic", "When lower-priority pods are evicted to make room for a more important one, how long do they get to shut down?",
     "Their graceful termination period, 30 seconds by default; then they are forcibly terminated.", ["30 seconds"],
     [("scheduling-eviction/pod-priority-preemption.md", "When pods are preempted, they receive their requested graceful termination period, which is by default 30 seconds.")]),
    ("q45", "semantic", "What two steps does the default scheduler use to pick a node for a pod?",
     "Filtering (find feasible nodes) and scoring (rank them).", ["filtering", "scoring"],
     [("scheduling-eviction/kube-scheduler.md", "kube-scheduler selects a node for the pod in a 2-step operation:")]),
    ("q46", "lexical", "What does requiredDuringSchedulingIgnoredDuringExecution node affinity do?",
     "The scheduler can't schedule the Pod unless the rule is met; it works like nodeSelector with a more expressive syntax.",
     ["unless the rule is met|can't schedule|cannot schedule"],
     [("scheduling-eviction/assign-pod-node.md", "`requiredDuringSchedulingIgnoredDuringExecution`: The scheduler can't schedule the Pod unless the rule is met.")]),
    # ---- architecture / overview ----
    ("q47", "semantic", "How often does the kubelet clean up unused images and unused containers?",
     "Unused images every five minutes and unused containers every minute.", ["five minutes|5 minutes", "every minute"],
     [("architecture/garbage-collection.md", "The kubelet performs garbage collection on unused images every five minutes and on unused containers every minute.")]),
    ("q48", "lexical", "What are the two types of cascading deletion?",
     "Foreground cascading deletion and background cascading deletion.", ["foreground", "background"],
     [("architecture/garbage-collection.md", "There are two types of cascading deletion, as follows:")]),
    ("q49", "semantic", "What everyday device is used to explain how a controller works?",
     "A thermostat: you set the desired temperature and it acts to bring the current state closer to the desired state.", ["thermostat"],
     [("architecture/controller.md", "Here is one example of a control loop: a thermostat in a room.")]),
    ("q50", "semantic", "How do nodes tell the API server they are still alive?",
     "The kubelet sends heartbeats through the Lease API: each Node has a Lease object with a matching name in the kube-node-lease namespace.",
     ["lease"],
     [("architecture/leases.md", "Kubernetes uses the Lease API to communicate kubelet node heartbeats to the Kubernetes API server.")]),
    ("q51", "lexical", "Which namespaces does Kubernetes start with?",
     "default, kube-node-lease, kube-public and kube-system.", ["default", "kube-node-lease", "kube-public", "kube-system"],
     [("overview/working-with-objects/namespaces.md", "Kubernetes starts with four initial namespaces:")]),
    ("q52", "lexical", "How long can the name segment of a label key be?",
     "63 characters or less, beginning and ending with an alphanumeric character.", ["63"],
     [("overview/working-with-objects/labels.md", "63 characters")]),
    ("q53", "semantic", "What is the pattern for packaging operational knowledge about running an app as custom software that extends the cluster?",
     "The operator pattern: software extensions that use custom resources to manage applications, following the control loop principle.",
     ["operator"],
     [("extend-kubernetes/operator.md", "Operators are software extensions to Kubernetes that make use of custom resources to manage applications and their components.")]),
    ("q54", "lexical", "What does RuntimeClass do?",
     "It selects the container runtime configuration used to run a Pod's containers.", ["container runtime configuration"],
     [("containers/runtime-class.md", "RuntimeClass is a feature for selecting the container runtime configuration.")]),
    ("q55", "lexical", "What are the three Pod Security Standards policies?",
     "Privileged, Baseline and Restricted.", ["privileged", "baseline", "restricted"],
     [("security/security-checklist.md", "The Pod Security Standards define three different policies, privileged, baseline and restricted")]),
]

UNANSWERABLE = [
    ("u01", "How much does a managed Kubernetes control plane cost per hour?"),
    ("u02", "Which company founded Heptio?"),
    ("u03", "What JVM heap size should I set for Kafka brokers running on Kubernetes?"),
    ("u04", "How do I provision a Kubernetes cluster with Terraform?"),
    ("u05", "What port does a Docker Swarm manager listen on?"),
    ("u06", "Who won the 2018 FIFA World Cup?"),
]


def _find(text: str, span: str) -> tuple[int, int] | None:
    pat = r"\s+".join(re.escape(t) for t in span.split())
    m = re.search(pat, text)
    return m.span() if m else None


def main():
    docs = {d.doc_id: d for d in read_docs()}
    out, bad = [], []
    for qid, style, q, a, facts, ev in QA:
        spans = []
        for doc_id, span in ev:
            d = docs.get(doc_id)
            loc = _find(d.text, span) if d else None
            if not loc:
                bad.append((qid, doc_id, span[:60]))
                continue
            spans.append({"doc_id": doc_id, "start": loc[0], "end": loc[1], "text": d.text[loc[0]:loc[1]]})
        out.append({"id": qid, "style": style, "answerable": True, "question": q, "answer": a,
                    "key_facts": facts, "evidence": spans})
    for qid, q in UNANSWERABLE:
        out.append({"id": qid, "style": "unanswerable", "answerable": False, "question": q,
                    "answer": "I don't know", "key_facts": [], "evidence": []})
    if bad:
        raise SystemExit(f"evidence not found: {bad}")
    p = Path(__file__).with_name("qa.jsonl")
    p.write_text("".join(json.dumps(r) + "\n" for r in out))
    n_ans = sum(r["answerable"] for r in out)
    print(f"wrote {len(out)} questions ({n_ans} answerable: "
          f"{sum(r['style'] == 'lexical' for r in out)} lexical, {sum(r['style'] == 'semantic' for r in out)} semantic; "
          f"{len(out) - n_ans} unanswerable) -> {p}")


if __name__ == "__main__":
    main()
