import { useState } from "react";
import "./ImageUploader.css";

interface ImageUploaderProps {
  animal: "cat" | "bird";
  onImageSelected: (file: File) => void;
}

function ImageUploader({
  animal,
  onImageSelected,
}: ImageUploaderProps) {
  const [isDragging, setIsDragging] = useState(false);

  const handleFile = (file: File) => {
    if (!file.type.startsWith("image/")) {
      return;
    }

    onImageSelected(file);
  };

  const handleChange = (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0];

    if (file) {
      handleFile(file);
    }
  };

  const handleDragOver = (
    event: React.DragEvent<HTMLLabelElement>
  ) => {
    event.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (
    event: React.DragEvent<HTMLLabelElement>
  ) => {
    event.preventDefault();
    setIsDragging(false);

    const file = event.dataTransfer.files[0];

    if (file) {
      handleFile(file);
    }
  };

  const animalLabel =
    animal === "cat" ? "cat" : "bird";

  return (
    <label
      className={`upload-area ${
        isDragging ? "dragging" : ""
      }`}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <div className="upload-icon">📷</div>

      <div className="upload-title">
        Upload a {animalLabel} image
      </div>

      <div className="upload-subtitle">
        Drag & drop an image here or click to browse
      </div>

      <input
        type="file"
        accept="image/*"
        onChange={handleChange}
      />
    </label>
  );
}

export default ImageUploader;