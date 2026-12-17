# VPC and subnet for the infrastructure.

resource "google_compute_network" "this" {
  name                    = "${var.name_prefix}-vpc"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "this" {
  name          = "${var.name_prefix}-subnet"
  ip_cidr_range = var.subnet_cidr
  region        = var.region
  network       = google_compute_network.this.id
}

# Optional firewall rules for standalone VMs.

resource "google_compute_firewall" "allow_ssh" {
  count = var.enable_vm_firewall_rules ? 1 : 0

  name    = "${var.name_prefix}-allow-ssh"
  network = google_compute_network.this.id

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }

  source_ranges = var.ssh_source_ranges
  target_tags   = ["ssh"]
}

resource "google_compute_firewall" "allow_app_port" {
  count = var.enable_vm_firewall_rules ? 1 : 0

  name    = "${var.name_prefix}-allow-app"
  network = google_compute_network.this.id

  allow {
    protocol = "tcp"
    ports    = [for p in concat([var.app_port], var.extra_ports) : tostring(p)]
  }

  source_ranges = var.app_source_ranges
  target_tags   = ["app-server"]
}

resource "google_compute_firewall" "allow_health_checks" {
  count = var.enable_vm_firewall_rules ? 1 : 0

  name    = "${var.name_prefix}-allow-health-checks"
  network = google_compute_network.this.id

  allow {
    protocol = "tcp"
  }

  source_ranges = ["35.191.0.0/16", "130.211.0.0/22"]
  target_tags   = ["app-server"]
}