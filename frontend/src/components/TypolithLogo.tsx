import quillLogo from "../assets/typolith-quill.png";

interface TypolithLogoProps {
  width?: number;
  height?: number;
  className?: string;
}

/** Frameless constellation-quill emblem from the original Typolith artwork. */
export function TypolithLogo({ width = 27, height = 40, className }: TypolithLogoProps) {
  return (
    <img
      src={quillLogo}
      alt=""
      width={width}
      height={height}
      className={className ? `typolith-quill-img ${className}` : "typolith-quill-img"}
      aria-hidden="true"
      draggable={false}
    />
  );
}
