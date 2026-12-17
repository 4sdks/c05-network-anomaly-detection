# Remote Terraform state - TFI C05

terraform {
  backend "gcs" {
    prefix = "c05-network-anomaly-detection/dev"
  }
}