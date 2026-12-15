# AWS EC2 — Linux SSH connection failures

## Check the instance and connection target

An engineer loses SSH access after a stop and start. Use the approved AWS profile, actual region and instance ID. These examples assume a Linux instance using the default SSH port.

```bash
REGION=ap-south-1
INSTANCE=i-0123456789abcdef0
aws sts get-caller-identity
aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE" --query 'Reservations[].Instances[].{State:State.Name,Public:PublicIpAddress,Private:PrivateIpAddress,Subnet:SubnetId,Groups:SecurityGroups[].GroupId}' --output table
aws ec2 describe-instance-status --region "$REGION" --instance-ids "$INSTANCE" --include-all-instances --query 'InstanceStatuses[].{System:SystemStatus.Status,Guest:InstanceStatus.Status}'
```

Confirm the expected account, running state and status checks. An automatically assigned public IPv4 address can change after stop/start. Verify the destination before changing network rules. Investigate failed system or instance checks through the infrastructure owner.

## Connection timed out on port 22

For `ssh: connect to host ... port 22: Connection timed out`, check the network path first. For direct public IPv4 access, verify a public address, an attached internet gateway and a subnet route to it. Confirm the instance security group permits inbound TCP 22 from the approved client egress IP, which may change on VPN. Keep access narrowly scoped.

Security groups are stateful. Custom network ACLs are stateless and must also permit outbound replies to the client's ephemeral ports. Check client firewall restrictions. For private-only instances use the established private network path or an already configured Session Manager connection. An outbound NAT gateway does not provide inbound SSH access.

## Connection refused versus Permission denied (publickey)

A refusal suggests an active rejection. Through an approved management session, verify the configured SSH port, host firewall and service status. On Amazon Linux check `systemctl status sshd`. On Ubuntu check `systemctl status ssh`.

`Permission denied (publickey)` means an SSH server responded. Verify the destination, AMI login user and matching private key. Common defaults are ec2-user for Amazon Linux and ubuntu for Ubuntu. On a Unix client restrict an overly permissive key file before retrying.

```bash
chmod 400 ./team.pem
ssh -o ConnectTimeout=10 -o IdentitiesOnly=yes -i ./team.pem ec2-user@HOST
```

Replace HOST with the verified address. Validate the host fingerprint through a trusted channel. Confirm login from the intended network and check the expected hostname. Never paste a private key into a ticket.

## Official reference

[Operator guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/TroubleshootingInstancesConnecting.html)
