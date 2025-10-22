// src/app/services/fuzzy.service.ts
import { Injectable } from '@angular/core';
import { HttpClient, HttpEvent, HttpHeaders } from '@angular/common/http';
import { Observable } from 'rxjs';
import { environment } from '../../environments/environment';

@Injectable({
  providedIn: 'root'
})
export class FuzzyService {

  private API_URL = environment.apiUrl; // configurable

  constructor(private http: HttpClient) {}

  uploadImage(formData: FormData): Observable<any> {
    return this.http.post<any>(`${this.API_URL}/upload`, formData);
  }

  predict(filename: string): Observable<any> {
    return this.http.post<any>(`${this.API_URL}/predict`, { filename });
  }
}
