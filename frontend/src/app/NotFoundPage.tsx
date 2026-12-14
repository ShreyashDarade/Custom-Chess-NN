import { Link } from "react-router";
import { Compass } from "lucide-react";
import { EmptyState } from "@/components/ui";

export function NotFoundPage() {
  return (
    <EmptyState icon={<Compass size={18} />} title="Page not found" action={<Link to="/">Go to the dashboard</Link>}>
      The page you were looking for doesn't exist.
    </EmptyState>
  );
}
