resource "google_storage_bucket" "model_artifacts" {
  name          = "${var.project_id}-c05-artifacts"
  project       = var.project_id
  location      = var.region
  storage_class = "STANDARD"

  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = true
  }

  force_destroy = false

  labels = {
    project     = "c05"
    environment = "dev"
    managed_by  = "terraform"
  }
}