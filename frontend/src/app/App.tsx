import { useState } from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { RouterProvider } from "react-router";
import { ToastProvider, useToast } from "@/components/ui";
import { createQueryClient } from "./queryClient";
import { SettingsProvider } from "./settings";
import { PlayerProvider } from "./player";
import { router } from "./router";

function DataLayer() {
  const toast = useToast();
  const [client] = useState(() => createQueryClient((title, message) => toast.error(title, message)));
  return (
    <QueryClientProvider client={client}>
      <PlayerProvider>
        <RouterProvider router={router} />
      </PlayerProvider>
    </QueryClientProvider>
  );
}

export function App() {
  return (
    <SettingsProvider>
      <ToastProvider>
        <DataLayer />
      </ToastProvider>
    </SettingsProvider>
  );
}
