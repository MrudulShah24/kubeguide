# AWS EC2 high CPU and burst credit exhaustion

## Establish scope and credit mode

A Linux API slows after a sustained traffic burst. Replace the example instance and region. Compare the incident window with request rate, deployment time and latency.

```
REGION=ap-south-1
ID=i-0123456789abcdef0
aws ec2 describe-instances --instance-ids "$ID" --region "$REGION" --query 'Reservations[].Instances[].InstanceType'
aws ec2 describe-instance-credit-specifications --instance-ids "$ID" --region "$REGION"
```

Use the second command only for burstable instances. Record standard or unlimited. For fixed-performance instances skip credit analysis.

## CPUCreditBalance reaches zero

In CloudWatch select AWS/EC2 and the affected InstanceId. Compare CPUUtilization with CPUCreditUsage and CPUCreditBalance at five-minute intervals. One credit represents one vCPU running at full utilization for one minute.

In Standard mode, exhausted credits can bring performance down toward baseline even while requests queue. In Unlimited mode, zero balance alone does not establish throttling. Check CPUSurplusCreditBalance for borrowed credits and CPUSurplusCreditsCharged for billed surplus. Review cost before changing mode.

## Find the busy process and verify recovery

From an approved Linux session, sample more than once.

```
uptime
top -b -d 2 -n 3
ps -eo pid,comm,%cpu,%mem --sort=-%cpu | head -n 12
```

Compare the busy process with scheduled jobs, retry volume and recent changes. High load with substantial I/O wait warrants storage checks before adding CPU. For a confirmed batch spike, reduce concurrency or stagger jobs. For sustained demand, evaluate capacity under representative load. Verify queue depth falls, latency returns to baseline and credits behave as expected over another traffic peak.

[Official guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/burstable-performance-instances-monitoring-cpu-credits.html)
