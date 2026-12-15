# AWS Lambda function timeout

## Confirm which deadline expired

A report request fails after 30 seconds. Find the invocation RequestId in CloudWatch Logs. Look for "Task timed out after" or a REPORT line containing "Status: timeout". Replace the example function and region.

```
aws lambda get-function-configuration --function-name daily-report --region ap-south-1 --query '{Timeout:Timeout,Memory:MemorySize,Vpc:VpcConfig.VpcId,Version:Version}'
aws logs tail /aws/lambda/daily-report --since 30m --region ap-south-1 --format short
```

Use the actual log group and deployed qualifier if applicable. If the caller returned a 504 while Lambda later completed successfully, investigate the caller or gateway deadline.

## Function stalls on an outbound request

Compare timestamps around DNS lookup, connection, first byte and processing. A VPC-attached function that loses internet access after migration needs a valid egress path. A public subnet alone does not give Lambda a public IP. Check private subnet routes to NAT for public IPv4 destinations or an appropriate VPC endpoint for supported AWS services. For RDS, verify the private database path and configured port instead.

## Bound retries and processing time

Compare CloudWatch Duration p95 and maximum with the configured timeout and input sizes. Check Init Duration when only cold invocations are slow. Set downstream connection and read deadlines plus bounded retries within the remaining execution budget. Reduce oversized batches or test more memory for CPU-heavy work.

Lambda allows 1 to 900 seconds. Increase timeout only for measured legitimate work. Before replaying a timed-out job, check for partial writes to avoid duplicate side effects. Verify a representative large input completes within both caller and function deadlines.

[Official guide](https://docs.aws.amazon.com/lambda/latest/dg/configuration-timeout.html)
