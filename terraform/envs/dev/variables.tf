variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "region" {
  description = "GCP region."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "GCP zone for the GKE cluster."
  type        = string
  default     = "us-central1-a"
}

variable "app_port" {
  description = "C05 inference service port."
  type        = number
  default     = 8080
}

variable "enable_gke" {
  description = "Enable the GKE cluster when required."
  type        = bool
  default     = false
}