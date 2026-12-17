output "artifact_registry_url" {
  description = "Docker image repository URL."
  value       = local.artifact_registry_url
}

output "artifacts_bucket" {
  description = "Cloud Storage bucket for model artifacts."
  value       = google_storage_bucket.model_artifacts.name
}

output "artifacts_bucket_uri" {
  description = "Cloud Storage URI for model artifacts."
  value       = "gs://${google_storage_bucket.model_artifacts.name}"
}

output "gke_cluster_name" {
  description = "GKE cluster name."
  value       = var.enable_gke ? module.gke[0].cluster_name : null
}

output "gke_get_credentials" {
  description = "Command to configure kubectl access."
  value       = var.enable_gke ? "gcloud container clusters get-credentials ${module.gke[0].cluster_name} --zone ${var.zone} --project ${var.project_id}" : null
}