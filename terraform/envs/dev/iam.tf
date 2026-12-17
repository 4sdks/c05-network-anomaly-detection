resource "google_service_account" "gke_nodes" {
  count        = var.enable_gke ? 1 : 0
  project      = var.project_id
  account_id   = "c05-gke-nodes"
  display_name = "C05 GKE Node Service Account"
  description  = "Dedicated service account for C05 GKE nodes."
}

resource "google_project_iam_member" "gke_nodes_role" {
  count   = var.enable_gke ? 1 : 0
  project = var.project_id
  role    = "roles/container.defaultNodeServiceAccount"
  member  = "serviceAccount:${google_service_account.gke_nodes[0].email}"
}

resource "google_artifact_registry_repository_iam_member" "gke_nodes_reader" {
  count      = var.enable_gke ? 1 : 0
  project    = var.project_id
  location   = var.region
  repository = "c05-models"
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.gke_nodes[0].email}"

  depends_on = [module.artifact_registry]
}