# Amazon RDS PostgreSQL connection failure

## Confirm endpoint and database status

An application cannot reconnect after maintenance. Substitute the actual DB instance identifier and region.

```
aws rds describe-db-instances --db-instance-identifier orders-db --region ap-south-1 --query 'DBInstances[0].{Status:DBInstanceStatus,Host:Endpoint.Address,Port:Endpoint.Port,Vpc:DBSubnetGroup.VpcId,Groups:VpcSecurityGroups[].VpcSecurityGroupId}'
```

Confirm the intended instance is available. Use the endpoint hostname and reported port in the client. A cached numeric IP can become stale after failover. Compare DNS results from the failing workload with its configured destination.

## Connection timed out versus refused

From an authorized application host with PostgreSQL client tools, replace the example endpoint and port.

```
HOST=orders-db.example.ap-south-1.rds.amazonaws.com
getent hosts "$HOST"
pg_isready -h "$HOST" -p 5432 -t 5
```

Exit 0 means accepting connections, 1 rejecting, 2 no response and 3 no attempt due to invalid parameters. For timeouts check client egress, routing, database security group ingress from the intended application source and network ACL return traffic. A refusal warrants checking endpoint, port and database state. Keep private databases private.

## Authentication failure or exhausted connections

"FATAL: password authentication failed for user" means the server responded. Verify the configured user and secret version after rotation without logging passwords. Refresh stale pooled connections after correcting credentials. A successful pg_isready check alone cannot verify login.

For "too many clients already", correlate CloudWatch DatabaseConnections with pool limits across all replicas. Fix leaked connections or cap pool concurrency. Verify an authenticated SELECT 1 through the application's normal TLS configuration, then confirm a real request succeeds and connection counts stabilize.

[Official guide](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/CHAP_Troubleshooting.html)
