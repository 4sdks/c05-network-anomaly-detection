# Trabajo Final Integrador - UNLu 2026
# Modelo C05 - Network Anomaly Detection

terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  name_prefix = "c05-dev"

  artifact_registry_url = "${var.region}-docker.pkg.dev/${var.project_id}/c05-models"
}

# Virtual Private Cloud

module "network" {
  source = "../../modules/network"

  name_prefix = local.name_prefix
  region      = var.region
  app_port    = var.app_port

  enable_vm_firewall_rules = false
}

# Docker image repository

module "artifact_registry" {
  source = "../../modules/artifact-registry"

  project_id    = var.project_id
  region        = var.region
  repository_id = "c05-models"
}

# Kubernetes cluster

module "gke" {
  source = "../../modules/gke"
  count  = var.enable_gke ? 1 : 0

  name          = "${local.name_prefix}-gke"
  zone          = var.zone
  environment   = "dev"
  network_id    = module.network.network_id
  subnetwork_id = module.network.subnetwork_id

  machine_type   = "e2-standard-2"
  node_count     = 2
  min_node_count = 2
  max_node_count = 2

  node_service_account = google_service_account.gke_nodes[0].email

  depends_on = [
    google_project_iam_member.gke_nodes_role,
    google_artifact_registry_repository_iam_member.gke_nodes_reader
  ]
}