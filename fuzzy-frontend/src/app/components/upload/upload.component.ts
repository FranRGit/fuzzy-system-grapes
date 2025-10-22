import { Component } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { FuzzyService } from '../../services/fuzzy.service';

@Component({
  selector: 'app-upload',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './upload.component.html',
  styleUrls: ['./upload.component.scss']
})
export class UploadComponent {
  selectedFile: File | null = null;
  previewUrl: string | null = null;
  result: string | null = null;
  clusterIndex: number | null = null;
  membership: number[] = [];
  uploading: boolean = false;
  fuzzyPrediction: any = null;   // guarda todo el JSON de backend
  clusterKeys: number[] = [];    // índices de clusters
  constructor(private fuzzyService: FuzzyService) {}

  onFileSelected(event: any) {
    this.selectedFile = event.target.files[0];
    if (this.selectedFile) {
      this.previewUrl = URL.createObjectURL(this.selectedFile);
    }
  }

  upload() {
    if (!this.selectedFile) return;

    this.uploading = true;
    this.result = null;
    this.clusterIndex = null;
    this.membership = [];

    const formData = new FormData();
    formData.append('file', this.selectedFile);

    // Paso 1: Subir imagen
    this.fuzzyService.uploadImage(formData).subscribe({
      next: (res) => {
        const filename = res.filename;

        // Paso 2: Predecir
        this.fuzzyService.predict(filename).subscribe({
          next: (res) => {
            // Guardar todo el objeto
            this.fuzzyPrediction = res;

            // Variables individuales
            this.result = res.class;                // nombre del cluster
            this.clusterIndex = res.cluster_index;  // índice del cluster asignado
            this.membership = res.membership;       // array de grados de pertenencia

            // Crear lista de índices para la tabla
            this.clusterKeys = Object.keys(res.mapa_clusters).map(k => Number(k));

            this.uploading = false;
          },
          error: (err) => {
            console.error(err);
            this.uploading = false;
          }
        });

      },
      error: (err) => {
        console.error(err);
        this.uploading = false;
      }
    });
  }

  get assignedMembership(): number {
    return this.clusterIndex !== null ? this.membership[this.clusterIndex] : 0;
  }
}
